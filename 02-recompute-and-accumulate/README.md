# Recompute and accumulate

![In plain words: Two trades save memory on one GPU. The first throws activations away and computes them again when needed. The second feeds the model small batches and adds up their gradients before one update.](../assets/callouts/02-recompute-and-accumulate-plain-words.svg)

When the model state fits on a graphics processing unit (GPU) and the activations do
not, two techniques trade something else for memory. Activation recomputation throws
activations away and rebuilds them during the backward pass, which costs up to about a
third more compute per step. Gradient accumulation splits the batch into micro-batches,
so only one micro-batch of activations is in memory at a time. Figure 1 shows
how much memory recomputation returns as the sequence grows.

![Activations grow with the square of context](../assets/diagrams/recompute.svg)

<sub><b>Figure 1.</b> Memory against sequence length for a Llama-3 8B shape at batch size 1, on a logarithmic scale, assuming the attention scores are stored. One line stores every activation and the other recomputes attention, and the dashed line is the 80 GB of one A100. Recomputing attention keeps memory far lower at every length, yet at the longest sequences it still exceeds one GPU.</sub>

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Explain why activations can be recomputed and nothing else can |
| 2 | Work out the compute cost of full recomputation |
| 3 | Say why selective recomputation targets attention |
| 4 | Explain how gradient accumulation separates batch size from activation memory |
| 5 | Choose between the two techniques for a given memory problem |

## Activation recomputation

Activations are kept through the forward pass because the backward pass needs them.
They are not data, though. They are the result of a computation, like scratch work on
paper, and a computation can be run again. Recomputation keeps only the input to each
layer. When the backward pass reaches a layer, it runs the forward pass of that layer
again to rebuild what it needs, uses it, and drops it. Memory for activations falls
from every layer at once to one layer at a time.

The price is compute. A training step is one forward pass and one backward pass, and
the backward pass costs about twice the forward pass. Recomputing everything adds one
more forward pass, which is roughly a third more work per step.

**Selective recomputation** recomputes only part of each layer, and it is the version
worth using. Not every activation is equally expensive to keep or equally cheap to
rebuild. The attention score tables take memory that grows with the square of the
sequence length, and they are cheap to compute again next to the large matrix
multiplies. Dropping only those, and keeping the rest, removes the fastest-growing term
for a small part of the cost.

Selective recomputation saves less on a modern stack. Fused attention kernels such as
FlashAttention never store the full score matrix in the first place, so part of what
selective recomputation would save is already saved.

## Four strategies compared

[`01_activation_recomputation.ipynb`](01_activation_recomputation.ipynb) works out the
memory and the floating-point operations (FLOPs) for four strategies across sequence
lengths, for the 8B, 70B and 405B Llama configurations. The table names what each
strategy drops and recomputes.

| Strategy | What is dropped and recomputed |
|---|---|
| No recomputation | Nothing. The baseline. |
| Recompute attention | Attention activations |
| Recompute feed-forward | Feed-forward activations |
| Recompute both | Everything inside the layer |

Figure 2 is the baseline, with every activation stored.

![Memory with no recomputation](../assets/results/02-recompute-and-accumulate/01_activation_recomputation-1.png)

<sub><b>Figure 2.</b> Computed training memory with no recomputation for the 8B, 70B and 405B Llama configurations at batch size 1, against sequence length. Each bar stacks the model state at the bottom and the stored activations above it. The attention activations make up most of the bar at long sequences.</sub>

Figure 3 is full recomputation, drawn on the same vertical scale. The model state
at the bottom of each bar is untouched. Everything that shrank was activations.

![Memory with full recomputation](../assets/results/02-recompute-and-accumulate/01_activation_recomputation-4.png)

<sub><b>Figure 3.</b> The same bars with full recomputation, on the same vertical scale as Figure 2. The model state is unchanged and the stored activations almost vanish, so the bars stay nearly flat as the sequence grows.</sub>

Figure 4 is the bill. For full recomputation the overhead is a fixed fraction
of the step, about a third at every sequence length. For the two selective strategies
it is smaller, and it is set by which part of the layer runs twice.

![Compute overhead of each strategy](../assets/results/02-recompute-and-accumulate/01_activation_recomputation-5.png)

<sub><b>Figure 4.</b> Computed extra compute per step for each strategy, as a percentage of a step with no recomputation, assuming a backward pass costs twice a forward pass. Recomputing both parts of the layer costs the same share at every sequence length. The cost of recomputing attention alone rises with sequence length, and the cost of recomputing feed-forward alone falls.</sub>

## Gradient accumulation

Recomputation shrinks the activations of one batch. Gradient accumulation makes the
batch itself smaller without making the batch the optimizer sees smaller. Split the
batch you want into micro-batches. Run a forward and a backward pass on each, and add
the gradients into a running total instead of stepping. Step once at the end, as
Figure 5 shows.

![Four small batches, one optimizer step](../assets/diagrams/grad-accumulation.svg)

<sub><b>Figure 5.</b> Gradient accumulation with four micro-batches. Each micro-batch runs its own forward and backward pass and adds its gradient to a running sum, and the optimizer steps once at the end. Only one micro-batch of activations is in memory at any moment.</sub>

Only one micro-batch of activations is alive at any moment, so peak activation memory
is set by the micro-batch, however large the effective batch is. The optimizer sees the
same summed gradient it would have seen from the full batch. The cost is time: the
micro-batches run one after another, so each optimizer step takes longer on the clock.

On several GPUs accumulation has a second effect. Gradients need to be synchronized
only when the optimizer is about to step, so accumulating over four micro-batches means
a quarter as many synchronizations.

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> Full recomputation adds about 33% to the compute of a step. Where does that number come from?</summary>

A step is a forward pass plus a backward pass worth about two forward passes, three units in all. Recomputing every layer adds one more forward pass, which is one unit on three.

</details>

<details>
<summary><b>2.</b> Selective recomputation of attention returns most of the memory for much less than 33%. Why is that possible?</summary>

The attention scores are the largest activations at long sequence lengths, because they grow with the square of the length. Computing them is a modest share of the FLOPs of the layer.

</details>

<details>
<summary><b>3.</b> You want an effective batch of 64 and only a batch of 16 fits. How many micro-batches do you accumulate, and how much activation memory does it take?</summary>

You accumulate four micro-batches of 16. Peak activation memory is that of one micro-batch, because each is released by its own backward pass before the next begins.

</details>

<details>
<summary><b>4.</b> Recomputation and accumulation both reduce activation memory. What does each one cost?</summary>

Recomputation costs compute, because layers run forward twice. Accumulation costs wall-clock time per optimizer step, because the micro-batches run one after another.

</details>

<details>
<summary><b>5.</b> The model state alone is larger than the GPU. Which of the two techniques helps?</summary>

Neither helps. Both act on activations. Model state that does not fit has to be spread across more than one GPU.

</details>

## What to remember

- Activations are the only memory that can be thrown away and rebuilt.
- Full recomputation costs about a third more compute per step.
- Selective recomputation drops what is expensive to keep and cheap to rebuild, which
  in a transformer is the attention scores.
- Gradient accumulation gives a large effective batch with the activation memory of a
  small one.

Both techniques are worth their cost when memory is what stops the run, and both are a
pure cost when it is not. Recomputation pays in compute and accumulation pays in time
per optimizer step. Neither touches the model state. When the weights, gradients and
optimizer state alone exceed one GPU, the state has to be spread over several GPUs.
