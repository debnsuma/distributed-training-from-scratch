# Recompute and accumulate

The model state fits. The activations do not. You have already cut the batch size to
one. There are two things left to try, and both trade something you have for memory you
do not.

![Activations grow with the square of context](../assets/diagrams/recompute.png)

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

## Gradient accumulation

Recomputation shrinks the activations of one batch. Gradient accumulation makes the
batch itself smaller without making the optimizer's batch smaller.

![Four small batches, one optimizer step](../assets/diagrams/grad-accumulation.png)

Split the batch you want into micro-batches. Run a forward and backward pass on each,
and add the gradients into a running total instead of stepping. Step once at the end.

Only one micro-batch of activations is alive at any moment, so peak activation memory is
set by the micro-batch, however large the effective batch is. The optimizer sees the
same summed gradient it would have seen from the full batch.

On several GPUs it has a second effect. Gradients only need to be synchronized when the
optimizer is about to step, so accumulating over four micro-batches means a quarter as
many synchronizations.

## What to remember

- Activations are the only memory that can be thrown away and rebuilt.
- Full recomputation costs about a third more compute per step.
- Selective recomputation drops what is expensive to keep and cheap to rebuild, which
  in a transformer is the attention scores.
- Gradient accumulation gives a large effective batch with the activation memory of a
  small one.
- Both are worth it when memory is what stops you, and a cost when it is not.
