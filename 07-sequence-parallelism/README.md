# Sequence parallelism from scratch

![In plain words: Between the big layers, each GPU only needs its own share of the words in the sentence. So hand out the words, and bring them back together only for the big layers.](../assets/callouts/07-sequence-parallelism-plain-words.svg)

Tensor parallelism cuts every large weight matrix into one slice per GPU. Split a model
across four GPUs that way and you might expect each to need a quarter of the memory.
It needs more than that, and the reason is easy to miss.

![What tensor parallelism leaves whole](../assets/diagrams/sp-leftover.svg)

The large layers are split. The small operations between them are not. Layer norm,
dropout and the additions that carry the signal from one layer to the next all work on
the complete activation, and under tensor parallelism every GPU keeps its own full copy
of it. Those copies say the same thing on every GPU. They are waste.

Sequence parallelism removes that waste. Between the large layers, each GPU keeps only
its own share of the tokens. The surprising part is what it costs in communication:
almost nothing, because of one fact about the all-reduce that tensor parallelism
already uses.

## Skill map

What this module teaches, one line per skill. Rate yourself on each before you
start and again at the end: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Point to the operations in a transformer block that tensor parallelism does not split, and say why it cannot |
| 2 | Explain why layer norm can be split along the tokens when it cannot be split along the hidden size |
| 3 | Show that an all-reduce is a reduce-scatter followed by an all-gather |
| 4 | Write down the shape of the activation at each point in a block, with and without sequence parallelism |
| 5 | Say which collective runs on the way forward and which on the way back, at both edges of a split region |
| 6 | Predict how much memory sequence parallelism saves at a given number of GPUs, and what it leaves untouched |

## Words you will meet

| Word | What it means here |
|---|---|
| **Token** | A piece of text, roughly a word. The model reads a sequence of them. |
| **Activation** | The numbers a layer produces while the model runs. One row per token, and `hidden` numbers in each row. |
| **Hidden size** | How many numbers describe one token. In this notebook it is 1,024. |
| **Layer norm** | A small step that rescales the numbers of one token so they have a steady average and spread. It needs all the numbers of that token, and nothing from any other token. |
| **Residual** | The habit of adding a layer's input back onto its output, so the signal has a straight path through the model. |
| **Dropout** | Randomly zeroing a few numbers during training so the model does not lean on any one of them. |
| **Collective** | One operation that every GPU takes part in together, such as adding up a tensor that each of them holds a piece of. |

## The baseline, plain tensor parallelism

Start from a block split by plain tensor parallelism. Six matrices get cut: the query, key and value
projections and the first feed-forward layer by columns, the output projection and the
second feed-forward layer by rows.

Everything that is **not** one of
those six matrices is still there, working on `x`, and `x` is the full activation: every
token, at full width, on every GPU.

| Operation | Why tensor parallelism cannot split it |
|---|---|
| Layer norm | It averages over all the hidden numbers of a token, so it needs the full width |
| The residual addition | It adds two full-width tensors |
| Dropout | It draws a mask over a full-width tensor |

None of these is expensive to compute. The cost is memory. Each one produces a tensor of
`batch x tokens x hidden` that has to be kept for the backward pass, and every GPU keeps
its own identical copy.

## The idea

Look again at why layer norm cannot be split. It needs every hidden number **of one
token**. It needs nothing from any other token. The same is true of dropout and of the
addition.

So there is a second way to cut the activation. Do not cut across the hidden numbers.
Cut between the tokens.

![Two ways to share out one activation](../assets/diagrams/sp-layouts.svg)

Think of a class marking a stack of exam papers. Each paper has to be read as a whole,
so you cannot give half of a page to one marker and half to another. You can give each
marker a different pile of papers.

That gives two layouts for the same activation.

| Layout | Each GPU holds | Good for |
|---|---|---|
| Split by hidden size | All tokens, a slice of each one's numbers | The large matrices, which is what tensor parallelism does |
| Split by tokens | Some tokens, all of each one's numbers | Layer norm, dropout, the residual addition |

The large layers need the first layout and everything between them can use the second.
A block has to switch between the two, and switching means communication. The question
is how much.

## One all-reduce is two smaller steps

Under plain tensor parallelism, a row-split layer ends with an all-reduce: every GPU
holds a partial sum, and afterwards every GPU holds the whole sum.

An all-reduce can be done in two steps.

1. **Reduce-scatter:** Add the partial sums, and leave each GPU with the total for its
   own share of the tokens.
2. **All-gather:** Each GPU sends its share to the others, so everyone has all of it.

![An all-reduce pulled apart in time](../assets/diagrams/sp-identity.svg)

Between step 1 and step 2, each GPU is holding exactly the "split by tokens" layout.
That is the opening. Do step 1 where the all-reduce used to be. Run layer norm, dropout
and the addition on the small tensors. Do step 2 just before the next large layer needs
all the tokens.

## The change in code

Almost nothing changes in the code. The block's forward pass stays as it is. Two names are swapped:

| | Plain tensor parallelism | With sequence parallelism |
|---|---|---|
| `enter`, going into the large layers | nothing to do, every GPU has all the tokens | **all-gather**: my tokens become all tokens |
| `leave`, coming out of them | **all-reduce** | **reduce-scatter**: add up, keep my tokens |

![One block with its two kinds of region](../assets/diagrams/sp-block.svg)

The same block, one step at a time:

![One activation moving through a block](../assets/diagrams/sp-flow.gif)

Two details are worth reading slowly.

**Going backwards, each collective turns into its partner:** The backward pass sends
gradients through the same points in the opposite direction. Where the forward pass
gathered tokens, the backward pass has a gradient for all tokens and must hand each GPU
its own share, summed: a reduce-scatter. Where the forward pass scattered, the backward
pass gathers. `layers.py` writes this down once, in `GatherTokens` and `ScatterTokens`.

**The small parameters need one extra step:** A layer norm's own weights are kept whole
on every GPU. Under sequence parallelism each GPU only ran that layer norm on its own
tokens, so it only has part of the gradient. The `backward` function in `tp_sp.py` adds
those parts together with one all-reduce per training step.

## The notebook

[`01_sequence_parallelism_from_scratch.ipynb`](01_sequence_parallelism_from_scratch.ipynb)
builds all of this and measures it. Its scripts are in `src/sp/`, and each one runs from
a terminal:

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

| Script | What it shows |
|---|---|
| `collectives.py` | On eight numbers, a reduce-scatter then an all-gather gives what an all-reduce gives |
| `vanilla_tp.py`, `tp_sp.py` | The block, split the plain way and with sequence parallelism. They differ in two names |
| `same_answer.py` | One GPU, tensor parallel, and tensor plus sequence parallel give the same loss and gradients |
| `trace_shapes.py` | The shape of every tensor in a block, both ways |
| `analyze_comm.py` | Every collective in a training step, counted and timed |
| `train.py` | Memory and step time, either way, at any sequence length |
| `where_memory_goes.py` | One step's memory, split into its parts |

### The shape of every tensor

One block on one of two GPUs, with a batch of 8 and 512 tokens.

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

The tensors between the large layers are halved. The ones inside them are untouched.
The gathered copy is the price: one full-size tensor at each entrance to the large
layers.

### What crosses the network

How many times each collective ran in one training step of the 8-block model:

| index | tensor parallel | with sequence parallelism |
|---|---|---|
| all-reduce | 32 | 0 |
| all-gather | 0 | 32 |
| reduce-scatter | 0 | 32 |
| shared gradients | 0 | 1 |

And the MiB each GPU sent:

| index | tensor parallel | with sequence parallelism |
|---|---|---|
| all-reduce | 256 | 0 |
| reduce-scatter | 0 | 128 |
| all-gather | 0 | 128 |
| shared gradients | 0 | 36 |
| total | 256 | 292 |

A reduce-scatter and an all-gather together move what one all-reduce moved. The extra
is one all-reduce per step for the small parameters that every GPU keeps whole, such as
the layer norm weights: each GPU only saw its own tokens, so their gradients have to be
added up.

It is not completely free in time. Two collectives started one after the other took
0.20 + 0.18 ms on a block's output here, against
0.17 ms for a single all-reduce, because each collective has a fixed
cost to start.

### Memory and speed

A training step adds activations and gradients on top of what the GPU holds at rest.
That added part, measured at 512 tokens:

| GPUs | step adds, tensor parallel | step adds, with sequence parallelism | saved | ms per step | final loss |
|---|---|---|---|---|---|
| 2 | 2.22 GB | 1.88 GB | 15% | 117 and 113 | 7.54 and 7.54 |
| 8 | 1.28 GB | 0.67 GB | 48% | 54 and 51 | 7.54 and 7.54 |

The saving grows with the number of GPUs, and it stays well short of `1 - 1/N`, because
the tensors inside the large layers are most of the total and they do not change.

Where one step's memory goes:

| GB on one of 2 GPUs | tensor parallel | tensor + sequence parallel |
|---|---|---|
| weights | 0.26 | 0.26 |
| activations kept by the blocks | 1.83 | 1.67 |
| the head and the loss | 0.14 | 0.07 |
| extra during the backward pass | 0.25 | 0.14 |

### Longer sequences

The same comparison on 8 GPUs as the sequence grows:

| tokens | tensor parallel | with sequence parallelism | saved |
|---|---|---|---|
| 256 | 0.63 GB | 0.32 GB | 49% |
| 512 | 1.28 GB | 0.67 GB | 48% |
| 1024 | 2.82 GB | 1.62 GB | 43% |
| 2048 | 6.66 GB | 4.59 GB | 31% |

![Activation memory against sequence length](../assets/results/07-sequence-parallelism/01_sequence_parallelism_from_scratch-1.png)

## What it does not fix

Look at how the saving changes as the sequence gets longer. Double the tokens and both
lines more than double, and the share that sequence parallelism saves shrinks.

The reason is one tensor that sequence parallelism never touches: the attention
weights. Attention compares every token with every other token, so that tensor has
`tokens x tokens` entries for each head. Every tensor sequence parallelism shrinks grows
in step with the sequence length. This one grows with its square, and it sits inside
the large layers, where each GPU needs all the tokens.

![What sequence parallelism leaves untouched](../assets/diagrams/sp-limit.svg)

So sequence parallelism is the right tool for the memory between the large layers, and
it is close to free, which is why systems that use tensor parallelism turn it on as a
matter of course. For sequences long enough that the attention table itself is the
problem, the tokens have to be split inside attention as well, and that takes a
different technique.

## Test yourself

Answer each one out loud or on paper before you open it. A question you cannot
answer points at the section to read again.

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

An all-reduce is a reduce-scatter followed by an all-gather, so the two collectives it uses move what the one all-reduce already moved, just at two different moments.

</details>

<details>
<summary><b>4.</b> The activation has shape (8, 512, 1024) and there are 4 GPUs. What shape does one GPU hold just after a reduce-scatter, and just after the next all-gather?</summary>

(8, 128, 1024) after the reduce-scatter: a quarter of the tokens at full width. (8, 512, 1024) after the all-gather: all the tokens again.

</details>

<details>
<summary><b>5.</b> On the way forward, entering the large layers is an all-gather. What runs at that same point on the way back, and why?</summary>

A reduce-scatter. The backward pass arrives with a gradient for all the tokens on every GPU, each a partial sum. They have to be added, and each GPU only needs the result for its own tokens.

</details>

<details>
<summary><b>6.</b> Find the flaw: "With 4 GPUs, sequence parallelism cuts activation memory to a quarter."</summary>

It cuts the tensors between the large layers to a quarter. The tensors inside the large layers, including the feed-forward network's wide activation and the attention weights, are unchanged, and it adds a gathered copy at each entrance. The measured saving is well short of three quarters.

</details>

<details>
<summary><b>7.</b> Find the flaw: "Sequence parallelism solves memory for very long sequences."</summary>

The attention weights have tokens x tokens entries per head and sequence parallelism does not touch them. As the sequence grows that tensor comes to dominate, and the share saved gets smaller.

</details>

## What to remember

- Tensor parallelism splits the large matrices. Layer norm, dropout and the residual
  additions are left working on a full copy of the activation on every GPU.
- Those operations work one token at a time, so the activation can be shared out by
  tokens for them.
- An all-reduce is a reduce-scatter followed by an all-gather. Sequence parallelism does
  the first where the all-reduce was and the second just before the next large layer.
- Going backwards, each collective becomes its partner.
- It saves a real share of activation memory for nearly the same communication, and the
  saving grows with the number of GPUs.
- It does nothing for the attention weights, which grow with the square of the sequence
  length.
