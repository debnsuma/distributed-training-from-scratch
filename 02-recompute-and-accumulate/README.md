# Recompute and accumulate

![In plain words: Two trades. Throw scratch work away and redo it when needed, paying time for memory. Or feed the model small bites and add up the lessons before changing anything.](../assets/callouts/02-recompute-and-accumulate-plain-words.svg)

The model state fits. The activations do not. You have already cut the batch size to
one. There are two things left to try, and both trade something you have for memory you
do not.

![Activations grow with the square of context](../assets/diagrams/recompute.svg)

## Skill map

What this module teaches, one line per skill. Rate yourself on each before you
start and again at the end: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Explain why activations can be recomputed and nothing else can |
| 2 | Work out the compute cost of full recomputation |
| 3 | Say why selective recomputation targets attention |
| 4 | Explain how gradient accumulation separates batch size from activation memory |
| 5 | Choose between the two for a given memory problem |

## Activation recomputation

Activations are kept through the forward pass because the backward pass needs them. But
they are not data. They are the result of a computation, and a computation can be run
again.

So keep only the input to each layer. When the backward pass reaches a layer, run that
layer's forward again to rebuild what it needs, use it, and drop it. Memory for
activations falls from every layer at once to one layer at a time.

The price is compute. A training step is one forward pass and one backward pass, and
the backward pass costs about twice the forward. Recomputing everything adds one more
forward pass, which is roughly a third more work per step.

**Selective recomputation** is the version worth using. Not every activation is equally
expensive to keep or equally cheap to rebuild. The attention scores take memory that
grows with the square of the sequence length and are cheap to recompute. Drop those and
keep the rest, and most of the memory comes back for a small part of the cost.

## The notebook

[`01_activation_recomputation.ipynb`](01_activation_recomputation.ipynb) works out the
memory and the FLOPs for four strategies across sequence lengths, for the 8B, 70B and
405B Llama configurations.

| Strategy | What is dropped and recomputed |
|---|---|
| No recomputation | Nothing. The baseline. |
| Recompute attention | Attention activations |
| Recompute feed-forward | Feed-forward activations |
| Recompute both | Everything inside the layer |

![Memory with no recomputation](../assets/results/02-recompute-and-accumulate/01_activation_recomputation-1.png)

![Memory with full recomputation](../assets/results/02-recompute-and-accumulate/01_activation_recomputation-4.png)

The first chart is the baseline and the second is full recomputation, on the same
vertical scale. The model state at the bottom of each bar is untouched. Everything that
shrank was activations.

![Compute overhead of each strategy](../assets/results/02-recompute-and-accumulate/01_activation_recomputation-5.png)

This is the bill. The overhead is a fixed fraction of the step, set by which part of
the layer is run twice.

One caveat for modern stacks. Fused attention kernels such as FlashAttention never
store the full score matrix in the first place, so part of what selective recomputation
would save is already saved.

Recomputation does not have to be all or nothing. The attention score tables are the
part of the activations that grows with the square of the sequence length, and they are
cheap to compute again next to the large matrix multiplies. Throwing away only those,
and keeping the rest, removes the fastest-growing term for a small cost in time.

## Gradient accumulation

Recomputation shrinks the activations of one batch. Gradient accumulation makes the
batch itself smaller without making the optimizer's batch smaller.

![Four small batches, one optimizer step](../assets/diagrams/grad-accumulation.svg)

Split the batch you want into micro-batches. Run a forward and backward pass on each,
and add the gradients into a running total instead of stepping. Step once at the end.

Only one micro-batch of activations is alive at any moment, so peak activation memory is
set by the micro-batch, however large the effective batch is. The optimizer sees the
same summed gradient it would have seen from the full batch.

On several GPUs it has a second effect. Gradients only need to be synchronized when the
optimizer is about to step, so accumulating over four micro-batches means a quarter as
many synchronizations.

## Test yourself

Answer each one out loud or on paper before you open it. A question you cannot
answer points at the section to read again.

<details>
<summary><b>1.</b> Full recomputation adds about 33% to a step's compute. Where does that number come from?</summary>

A step is a forward pass plus a backward pass worth about two forwards: three units. Recomputing every layer adds one more forward, one unit on three.

</details>

<details>
<summary><b>2.</b> Selective recomputation of attention gets most of the memory back for much less than 33%. Why is that possible?</summary>

Attention's scores are the largest activations at long sequence lengths, because they grow with the square of the length, while computing them is a modest share of the layer's FLOPs.

</details>

<details>
<summary><b>3.</b> You want an effective batch of 64 and only a batch of 16 fits. How many micro-batches do you accumulate, and how much activation memory does it take?</summary>

Four micro-batches of 16. Peak activation memory is that of one micro-batch, because each is released by its own backward pass before the next begins.

</details>

<details>
<summary><b>4.</b> Recomputation and accumulation both reduce activation memory. What does each one cost?</summary>

Recomputation costs compute: layers are run forward twice. Accumulation costs wall-clock time per optimizer step, because the micro-batches run one after another.

</details>

<details>
<summary><b>5.</b> The model state alone is larger than the GPU. Which of the two techniques helps?</summary>

Neither. Both act on activations. Model state that does not fit has to be spread across more than one GPU.

</details>

## What to remember

- Activations are the only memory that can be thrown away and rebuilt.
- Full recomputation costs about a third more compute per step.
- Selective recomputation drops what is expensive to keep and cheap to rebuild, which
  in a transformer is the attention scores.
- Gradient accumulation gives a large effective batch with the activation memory of a
  small one.
- Both are worth it when memory is what stops you, and a cost when it is not.
