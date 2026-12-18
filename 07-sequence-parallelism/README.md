# Sequence parallelism from scratch

![In plain words: Between the large layers, each GPU needs only its own share of the words in the sentence. The words are handed out there and brought back together only for the large layers.](../assets/callouts/07-sequence-parallelism-plain-words.svg)

Tensor parallelism cuts every large weight matrix into one slice per GPU, yet each GPU
still keeps a full copy of the activations between those matrices. Sequence parallelism
shares those activations out by tokens, so each of N GPUs keeps 1/N of them. Measured
here on a model of about 120 million weights, the memory a training step adds falls by
a share that grows with the number of GPUs and stays well short of `1 - 1/N`. Each GPU
sends almost the same amount of data as before.

The waste sits between the large layers. Tensor parallelism splits the large layers,
which are attention and the feed-forward network. It does not split the small
operations between them: layer norm, dropout and the additions that carry the signal
from one layer to the next. As Figure 1 shows, each of those works on the
complete activation, so every GPU keeps its own identical copy.

![What tensor parallelism leaves whole](../assets/diagrams/sp-leftover.svg)

<sub><b>Figure 1.</b> One transformer block on one GPU under tensor parallelism, in the order the data passes through it. The filled boxes are the large layers, where each GPU holds a 1/N slice. The outlined boxes are layer norm, dropout and the additions, which work on every token at full width and hold the same full copy on every GPU.</sub>

Sequence parallelism removes those copies. Between the large layers, each GPU keeps
only its own share of the tokens, and it collects all the tokens again only when a
large layer needs them. The switch adds almost no communication. The all-reduce that
tensor parallelism already runs can be done as two smaller operations, and together
they move the same data.

On 8 A100 GPUs joined by NVLink, with 512 tokens, a training step adds
1.28 GB under plain tensor parallelism and
0.67 GB with sequence parallelism, which is 48%
less. A step takes 54 ms without it and
51 ms with it. The saving shrinks as the sequence grows,
because sequence parallelism does not shrink the tensors inside attention.

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Point to the operations in a transformer block that tensor parallelism does not split, and say why it cannot |
| 2 | Explain why layer norm can be split along the tokens when it cannot be split along the hidden size |
| 3 | Show that an all-reduce is a reduce-scatter followed by an all-gather |
| 4 | Write down the shape of the activation at each point in a block, with and without sequence parallelism |
| 5 | Say which collective runs on the way forward and which on the way back, at both edges of a split region |
| 6 | Predict how much memory sequence parallelism saves at a given number of GPUs, and what it leaves untouched |

## Words you will meet

The table defines the words this page uses for the parts of a model.

| Word | What it means here |
|---|---|
| **Token** | A piece of text, roughly a word. The model reads a sequence of them. |
| **Activation** | The numbers a layer produces while the model runs. One row per token, and `hidden` numbers in each row. |
| **Hidden size** | How many numbers describe one token. In this model it is 1,024. |
| **Layer norm** | A small step that rescales the numbers of one token so they have a steady average and spread. It needs all the numbers of that token, and nothing from any other token. |
| **Residual** | Adding a layer's input back onto its output, so the signal has a straight path through the model. |
| **Dropout** | Setting a few numbers to zero at random during training, so the model does not lean on any one of them. |
| **Collective** | One operation that every GPU takes part in together, such as adding up a tensor that each of them holds a piece of. |

## The baseline

Plain tensor parallelism leaves three operations in every block working on the full
activation, and the memory they hold is what sequence parallelism removes.
Start from a block split by plain tensor parallelism. Six matrices are cut: the query, key and value
projections and the first feed-forward layer by columns, the output projection and the
second feed-forward layer by rows.

Everything other than those six
matrices still works on `x`, and `x` is the full activation: every token, at full
width, on every GPU. The table lists the three operations and says why a cut along the
hidden size cannot help them.

| Operation | Why tensor parallelism cannot split it |
|---|---|
| Layer norm | It averages over all the hidden numbers of a token, so it needs the full width |
| The residual addition | It adds two full-width tensors |
| Dropout | It draws a mask over a full-width tensor |

None of these is expensive to compute. The cost is memory. Each one produces a tensor of
`batch x tokens x hidden` that is kept for the backward pass, and every GPU keeps its
own identical copy.

## Split by tokens instead

Layer norm, dropout and the residual addition can each run on a share of the tokens, so
the activation between the large layers can be cut between tokens. Look again at why
layer norm cannot be split along the hidden size. It needs every hidden number of one
token, and it needs nothing from any other token. The same holds for dropout and for
the addition.

Think of a class that marks a stack of exam papers. Each paper is read as a whole, so
half of a page cannot go to one marker and the other half to another. Each marker can
take a different pile of papers. The tokens are the papers and the GPUs are the markers.

Figure 2 shows the two layouts this gives for the same activation, and the table
under it says what each layout is good for.

![Two ways to share out one activation](../assets/diagrams/sp-layouts.svg)

<sub><b>Figure 2.</b> One activation of 4 tokens (rows) with 8 hidden numbers each (columns), shared between two GPUs in two ways. Each shade of blue is one GPU. Split by hidden size, a GPU holds all tokens and half of each one's numbers, which the large layers need; split by tokens, it holds half the tokens and all of each one's numbers, which is enough for layer norm, dropout and the addition.</sub>

| Layout | Each GPU holds | Good for |
|---|---|---|
| Split by hidden size | All tokens, a slice of each one's numbers | The large matrices, which is what tensor parallelism does |
| Split by tokens | Some tokens, all of each one's numbers | Layer norm, dropout, the residual addition |

The large layers need the first layout, and everything between them can use the second.
A block therefore switches between the two layouts, and each switch means
communication. The next section answers how much.

## An all-reduce in two halves

An all-reduce is a reduce-scatter followed by an all-gather, and sequence parallelism
uses the gap between the two. Under plain tensor parallelism, a row-split layer ends
with an all-reduce: every GPU holds a partial sum, and afterwards every GPU holds the
whole sum. The same result comes from two steps.

1. **Reduce-scatter:** add the partial sums, and leave each GPU with the total for its
   own share of the tokens.
2. **All-gather:** send each GPU's share to the others, so every GPU holds all of it.

Between step 1 and step 2, each GPU holds the split-by-tokens layout. As
Figure 3 shows, sequence parallelism runs step 1 where the all-reduce was.
Layer norm, dropout and the addition then run on the small tensors. Step 2 runs right
before the next large layer needs all the tokens.

![An all-reduce pulled apart in time](../assets/diagrams/sp-identity.svg)

<sub><b>Figure 3.</b> The end of a row-split layer on two GPUs, done two ways, with the network in amber. In the top row one all-reduce adds the partial sums, and every GPU runs layer norm, dropout and the addition on all tokens. In the bottom row a reduce-scatter leaves each GPU the sum for its own tokens, the small operations run on that share, and an all-gather restores all tokens, so the same data moves either way.</sub>

## Two names change

Almost nothing changes in the code. The block's forward pass stays as it is. Two names are swapped, and the table says what each one does in the
two versions.

| | Plain tensor parallelism | With sequence parallelism |
|---|---|---|
| `enter`, going into the large layers | nothing to do, every GPU has all the tokens | all-gather: my tokens become all tokens |
| `leave`, coming out of them | all-reduce | reduce-scatter: add up, keep my tokens |

Figure 4 shows where the two collectives sit in a block, and Figure 5 plays
the same block one step at a time.

![One block with its two kinds of region](../assets/diagrams/sp-block.svg)

<sub><b>Figure 4.</b> One transformer block on two GPUs with sequence parallelism, the attention half on top and the feed-forward half below. Light boxes hold a GPU's own tokens at full width, dark boxes hold all tokens and a slice of the layer, and amber boxes are the collectives that convert between the two. Each half enters the large layers through an all-gather and leaves them through a reduce-scatter.</sub>

![One activation moving through a block](../assets/diagrams/sp-flow.gif)

<sub><b>Figure 5.</b> The block of Figure 4 as an animation, one step per frame, with the same colours. Each GPU starts with its own tokens, an all-gather brings all tokens together for the large layers, and a reduce-scatter adds the partial sums and returns each GPU its own tokens. The activation changes layout four times in one block.</sub>

**Each collective turns into its partner on the way back:** The backward pass sends
gradients through the same points in the opposite direction. Where the forward pass
gathers tokens, the backward pass holds a gradient for all tokens and must hand each
GPU its own share, summed. That is a reduce-scatter. Where the forward pass scatters,
the backward pass gathers. `layers.py` writes this down once, in `GatherTokens` and
`ScatterTokens`.

**The small weights need one extra step:** A layer norm keeps its own weights whole on
every GPU. Under sequence parallelism each GPU runs that layer norm on its own tokens
only, so it holds only part of the gradient. The `backward` function in `tp_sp.py` adds
those parts together with one all-reduce per training step.

## The notebook

[`01_sequence_parallelism_from_scratch.ipynb`](01_sequence_parallelism_from_scratch.ipynb)
builds each piece above and measures it. [`WALKTHROUGH.md`](WALKTHROUGH.md) follows one
tiny block through the same steps by hand, with every number written out. The
notebook's scripts are in `src/sp/`, and each one runs from a terminal:

```bash
cd 07-sequence-parallelism/src/sp
uv run python -m torch.distributed.run --nproc_per_node 2 collectives.py
uv run python -m torch.distributed.run --nproc_per_node 2 same_answer.py
uv run python -m torch.distributed.run --nproc_per_node 2 trace_shapes.py
uv run python -m torch.distributed.run --nproc_per_node 2 analyze_comm.py
uv run python -m torch.distributed.run --nproc_per_node 8 train.py tp
uv run python -m torch.distributed.run --nproc_per_node 8 train.py sp
uv run python -m torch.distributed.run --nproc_per_node 2 where_memory_goes.py
```

The table says what each script shows.

| Script | What it shows |
|---|---|
| `collectives.py` | On eight numbers, a reduce-scatter then an all-gather gives what an all-reduce gives |
| `vanilla_tp.py`, `tp_sp.py` | The block, split the plain way and with sequence parallelism. They differ in two names |
| `same_answer.py` | One GPU, tensor parallelism, and tensor parallelism plus sequence parallelism give the same loss and gradients |
| `trace_shapes.py` | The shape of every tensor in a block, both ways |
| `analyze_comm.py` | Every collective in a training step, counted and timed |
| `train.py` | Memory and step time, either way, at any sequence length |
| `where_memory_goes.py` | One step's memory, split into its parts |

### Shapes in one block

The table lists every tensor in one block on one of two GPUs, with a batch of 8 and 512
tokens. Compare the two middle columns row by row. The last column calls the large
layers the split layers.

| stop in the block | tensor parallel | with sequence parallelism | kind |
|---|---|---|---|
| block input | 8 x 512 x 1024 | 8 x 256 x 1024 | between the split layers |
| layer norm 1 | 8 x 512 x 1024 | 8 x 256 x 1024 | between the split layers |
| what Q, K and V read | 8 x 512 x 1024 | 8 x 512 x 1024 | gathered copy |
| Q | 8 x 512 x 512 | 8 x 512 x 512 | inside the split layers |
| K | 8 x 512 x 512 | 8 x 512 x 512 | inside the split layers |
| V | 8 x 512 x 512 | 8 x 512 x 512 | inside the split layers |
| attention weights | 8 x 8 x 512 x 512 | 8 x 8 x 512 x 512 | inside the split layers |
| output projection | 8 x 512 x 1024 | 8 x 256 x 1024 | between the split layers |
| dropout 1 | 8 x 512 x 1024 | 8 x 256 x 1024 | between the split layers |
| layer norm 2 | 8 x 512 x 1024 | 8 x 256 x 1024 | between the split layers |
| what the up projection reads | 8 x 512 x 1024 | 8 x 512 x 1024 | gathered copy |
| up projection | 8 x 512 x 2048 | 8 x 512 x 2048 | inside the split layers |
| GELU | 8 x 512 x 2048 | 8 x 512 x 2048 | inside the split layers |
| down projection | 8 x 512 x 1024 | 8 x 256 x 1024 | between the split layers |
| dropout 2 | 8 x 512 x 1024 | 8 x 256 x 1024 | between the split layers |

The tensors between the large layers are halved, and the ones inside them are
unchanged. The gathered copy is the cost: one full-size tensor at each entrance to the
large layers.

### What crosses the network

The first table counts how many times each collective runs in one training step of the
8-block model.

| index | tensor parallel | with sequence parallelism |
|---|---|---|
| all-reduce | 32 | 0 |
| all-gather | 0 | 32 |
| reduce-scatter | 0 | 32 |
| shared gradients | 0 | 1 |

The second table gives the data each GPU sends, in mebibytes (one mebibyte is 2^20
bytes).

| index | tensor parallel | with sequence parallelism |
|---|---|---|
| all-reduce | 256 | 0 |
| reduce-scatter | 0 | 128 |
| all-gather | 0 | 128 |
| shared gradients | 0 | 36 |
| total | 256 | 292 |

A reduce-scatter and an all-gather together move what one all-reduce moves. The extra
traffic is the row named shared gradients. It is one all-reduce per step for the small
weights that every GPU keeps whole, such as the layer norm weights. Each GPU sees only
its own tokens, so the gradients of those weights have to be added up.

Time is where sequence parallelism costs something. On a block's output on this
machine, two collectives started one after the other took
0.20 + 0.19 ms, against 0.18 ms
for a single all-reduce. Each collective has a fixed cost to start, and the pair pays
it twice. The step times in the next section show what that comes to over a whole
training step.

### Memory and speed

A training step adds activations and gradients on top of what the GPU holds at rest.
The table gives that added part at 512 tokens, with the step time and the final loss of
both versions.

| GPUs | step adds, tensor parallel | step adds, with sequence parallelism | saved | ms per step | final loss |
|---|---|---|---|---|---|
| 2 | 2.22 GB | 1.88 GB | 15% | 117 and 113 | 7.54 and 7.54 |
| 8 | 1.28 GB | 0.67 GB | 48% | 54 and 51 | 7.54 and 7.54 |

The saving grows with the number of GPUs. It stays well short of `1 - 1/N`, because the
tensors inside the large layers are most of the total and they do not change.

The next table splits the memory of one step on one of 2 GPUs into its parts. Three of
the four parts shrink, and the weights stay the same.

| GB on one of 2 GPUs | tensor parallel | tensor + sequence parallel |
|---|---|---|
| weights | 0.26 | 0.26 |
| activations kept by the blocks | 1.83 | 1.67 |
| the head and the loss | 0.14 | 0.07 |
| extra during the backward pass | 0.25 | 0.14 |

### Longer sequences

The table repeats the comparison on 8 GPUs as the sequence grows, and
Figure 6 plots it.

| tokens | tensor parallel | with sequence parallelism | saved |
|---|---|---|---|
| 256 | 0.63 GB | 0.32 GB | 49% |
| 512 | 1.28 GB | 0.67 GB | 48% |
| 1024 | 2.82 GB | 1.62 GB | 43% |
| 2048 | 6.66 GB | 4.59 GB | 31% |

![Activation memory against sequence length](../assets/results/07-sequence-parallelism/01_sequence_parallelism_from_scratch-1.png)

<sub><b>Figure 6.</b> Memory added by one training step on 8 GPUs against sequence length, measured on the model of about 120 million weights. The upper line is plain tensor parallelism and the lower line adds sequence parallelism. The share saved falls from 49% at 256 tokens to 31% at 2,048 tokens, because the attention weights grow with the square of the sequence length and are not split.</sub>

## What it does not fix

Sequence parallelism saves a smaller share as the sequence grows. In the sweep above,
each doubling of the tokens more than doubles the memory of both versions, and the
share saved shrinks.

The reason is one tensor that sequence parallelism never touches: the attention
weights. These are not model weights. They are the table attention builds to record how
much each token draws on every other token, so the tensor has `tokens x tokens` entries
for each head. Every tensor that sequence parallelism shrinks grows in step with the
sequence length. This one grows with its square, and it sits inside the large layers,
where each GPU needs all the tokens. Figure 7 sets the three kinds of tensor side
by side.

![What sequence parallelism leaves untouched](../assets/diagrams/sp-limit.svg)

<sub><b>Figure 7.</b> The three kinds of activation one GPU holds, each with its size and what sequence parallelism does to it. The tensors between the large layers are divided by N. The feed-forward activation and the attention weights are unchanged, and the attention weights are the only tensor that grows with the square of the sequence length.</sub>

Sequence parallelism fits the memory between the large layers, and it costs little: one
extra all-reduce per step and the start cost of the extra collectives. Systems that use
tensor parallelism therefore turn it on as a matter of course. For sequences long
enough that the attention weights themselves are the problem, the tokens have to be
split inside attention as well, and that takes a different technique.

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> Name three operations in a transformer block that plain tensor parallelism leaves working on the full activation.</summary>

Layer norm, dropout and the residual addition. Each needs the full hidden width of a token, so cutting along the hidden size does not help them.

</details>

<details>
<summary><b>2.</b> Layer norm cannot be split across the hidden size. Why can it be split across tokens?</summary>

It computes an average and a spread over the hidden numbers of one token at a time. It never looks at another token, so a GPU holding some of the tokens, each complete, can run it on those.

</details>

<details>
<summary><b>3.</b> In one sentence, why does sequence parallelism add almost no communication?</summary>

An all-reduce is a reduce-scatter followed by an all-gather, so the two collectives it uses move what the one all-reduce already moved, at two different moments.

</details>

<details>
<summary><b>4.</b> The activation has shape (8, 512, 1024) and there are 4 GPUs. What shape does one GPU hold just after a reduce-scatter, and just after the next all-gather?</summary>

(8, 128, 1024) after the reduce-scatter: a quarter of the tokens at full width. (8, 512, 1024) after the all-gather: all the tokens again.

</details>

<details>
<summary><b>5.</b> On the way forward, entering the large layers is an all-gather. What runs at that same point on the way back, and why?</summary>

A reduce-scatter. The backward pass arrives with a gradient for all the tokens on every GPU, each a partial sum. The partial sums have to be added, and each GPU needs the result for its own tokens only.

</details>

<details>
<summary><b>6.</b> Find the flaw: "With 4 GPUs, sequence parallelism cuts activation memory to a quarter."</summary>

It cuts the tensors between the large layers to a quarter. The tensors inside the large layers, including the feed-forward network's wide activation and the attention weights, are unchanged, and it adds a gathered copy at each entrance. The measured saving is well short of three quarters.

</details>

<details>
<summary><b>7.</b> Find the flaw: "Sequence parallelism solves memory for very long sequences."</summary>

The attention weights have tokens x tokens entries per head and sequence parallelism does not touch them. As the sequence grows that tensor takes most of the memory, and the share saved gets smaller.

</details>

## What to remember

- Tensor parallelism splits the large matrices. Layer norm, dropout and the residual
  additions still work on a full copy of the activation on every GPU.
- Those operations work one token at a time, so sequence parallelism shares the
  activation out by tokens for them.
- An all-reduce is a reduce-scatter followed by an all-gather. Sequence parallelism
  runs the first where the all-reduce was and the second right before the next large
  layer. On the way back, each collective becomes its partner.
- On this machine it saves 15% of the memory a step adds on 2 GPUs and 48% on 8 GPUs, a share that grows with the number of GPUs and stays short of `1 - 1/N`.
  The cost is one extra all-reduce per step and the start cost of the extra collectives.
- It does nothing for the attention weights, which grow with the square of the sequence
  length.

These results say when to use it. Sequence parallelism belongs wherever tensor
parallelism runs, because it lowers activation memory for nearly the same traffic. Its
limit is the tensors inside the large layers: the larger their share of the memory, the
less it saves, and long sequences push memory there. The question it leaves open is how
to split the attention weights themselves, which needs the tokens split inside
attention.
