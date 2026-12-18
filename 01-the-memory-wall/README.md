# The memory wall

![In plain words: Training stores more than the model. For every weight it also keeps a gradient and the optimizer state, and every layer keeps its intermediate results, called activations.](../assets/callouts/01-the-memory-wall-plain-words.svg)

Training holds far more in memory than the weights of the model. With the AdamW
optimizer in mixed precision, every parameter costs 16 bytes, and the weights are only
2 of them. Llama-3 8B is 16 GB of weights, so it looks as if it fits five times over on
an 80 GB A100 graphics processing unit (GPU), yet it needs 128 GB and runs out of
memory before the first optimizer step, as Figure 1 shows. This page derives the 16
bytes, adds the activations, and then measures a real run: a 1.24B-parameter
model with 20 GB of model state peaks at 44 GB on this machine.

![Training an 8B model needs 128 GB](../assets/diagrams/memory-wall.svg)

<sub><b>Figure 1.</b> Memory needed to train Llama-3 8B with AdamW in mixed precision, before any activation is stored. The four blocks are the weights, the gradients, the full-precision master copy of the weights, and the two running averages of Adam. Together they exceed the 80 GB of one A100, and the weights are one eighth of the total.</sub>

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | List the four things a training step holds in memory |
| 2 | Derive 16 bytes per parameter for mixed-precision AdamW |
| 3 | Say which terms depend on the model and which depend on the batch |
| 4 | Read a measured memory timeline and locate the peak |
| 5 | Explain why a measured peak is above the formula |

## What a training step keeps

A training step is a forward pass, a backward pass and an optimizer step, and each of
them leaves something in memory. Figure 2 follows one step through a four-layer
model.

![One training step holds three kinds of memory](../assets/diagrams/training-step.svg)

<sub><b>Figure 2.</b> One training step on a four-layer model. The forward pass keeps the activations of every layer until the backward pass uses them. The backward pass produces one gradient per layer, and the optimizer turns each gradient into an update while it keeps a state of its own.</sub>

- The **forward pass** produces activations, the outputs of each layer. They cannot be
  freed, because the backward pass needs every one of them to compute gradients. This
  is why training needs more memory than inference.
- The **backward pass** produces one gradient per parameter.
- The **optimizer** keeps its own state. For Adam that is two running averages per
  parameter, plus a full-precision copy of the weights when training in mixed precision.

## Sixteen bytes per parameter

Mixed precision uses two number formats. The weights and gradients are in bf16, which
takes 2 bytes per value, and the optimizer works in fp32, which takes 4. The table adds
up what one parameter costs.

| What | Precision | Bytes per parameter |
|---|---|---|
| Weights | bf16 | 2 |
| Gradients | bf16 | 2 |
| Master copy of the weights | fp32 | 4 |
| Adam momentum | fp32 | 4 |
| Adam variance | fp32 | 4 |
| Total | | 16 |

Multiply by the parameter count and the surprise goes away. Eight billion parameters
times sixteen bytes is 128 GB, before a single activation. These terms depend on the
parameter count and nothing else. Batch size does not change them, and sequence length
does not change them. The only way to make them smaller on one GPU is a smaller model.

The next table repeats the multiplication for four model sizes. The last column is for
a setup that also keeps a full-precision buffer to add gradients up in, which costs
four more bytes per parameter.

| Parameters | At 16 bytes each | At 20 bytes each |
|---|---|---|
| 1 billion | 16 GB | 20 GB |
| 7 billion | 112 GB | 140 GB |
| 70 billion | 1,120 GB | 1,400 GB |
| 405 billion | 6,480 GB | 8,100 GB |

Three released models give a sense of scale. The last column counts the 80 GB GPUs
needed to hold the model state and nothing else.

| Model | Kind | Parameters | Model state at 16 bytes | 80 GB GPUs for the state alone |
|---|---|---|---|---|
| Llama 3.1 405B | dense | 405B | 6.5 TB | 81 |
| GLM-4.6 | mixture of experts | 357B | 5.7 TB | 71 |
| DeepSeek-V3 | mixture of experts | 671B | 10.7 TB | 134 |

Memory follows the total parameter count, even for a model that uses few parameters
per token. A mixture-of-experts model sends each token through only a few of its many
small feed-forward networks, so DeepSeek-V3 uses about 37B of its 671B parameters per
token. That makes it cheaper to compute. It does not make it cheaper to hold, because
every parameter still needs its weights, its gradient and its optimizer state.

## Activations of one attention layer

Activations behave in the opposite way to the model state. They grow with batch size
and sequence length, and the attention scores grow with the square of the sequence
length. Counting one attention layer shows where the square comes from. Write `b` for
the batch size, `s` for the number of tokens and `h` for the hidden size, and count what
the layer leaves in memory at two bytes per value.

| Tensor | Values | Bytes |
|---|---|---|
| The input, the queries, keys and values, and the output | 5 tensors of `b x s x h` | `10 b s h` |
| The score table and the attention weights made from it | 2 tensors of `b x heads x s x s` | `4 heads b s^2` |
| A dropout mask, one byte per value | `b x s x h` | `b s h` |
| Total | | `11 b s h + 4 heads b s^2` |

Put numbers in: 8 sequences of 4,096 tokens, a hidden size of 4,096 and 32 heads.

```text
11 b s h          = 11 x 8 x 4096 x 4096        = 1.5 GB
4 heads b s^2     = 4 x 32 x 8 x 4096 x 4096    = 17.2 GB
```

The second line has the square in it, and it is already the larger. Double the sequence
length and the first line doubles while the second grows fourfold. A fused attention
kernel that never writes the score table to memory avoids the second term, which is one
reason such kernels exist.

## The four terms computed

[`01_memory_anatomy_of_an_llm.ipynb`](01_memory_anatomy_of_an_llm.ipynb) counts the
parameters of a transformer from its shape and turns the count into the four memory
terms: weights, gradients, optimizer state and activations. It then plots them against
sequence length for the 8B, 70B and 405B Llama configurations. Figure 3 is the
result.

![Memory against sequence length](../assets/results/01-the-memory-wall/01_memory_anatomy_of_an_llm-1.png)

<sub><b>Figure 3.</b> Computed training memory for the 8B, 70B and 405B Llama configurations at batch size 1, for sequence lengths from 1K to 16K tokens. Each bar stacks weights, gradients, optimizer state and activations. The first three do not change with sequence length, while activations are a sliver of the bar at 1K tokens and most of it at 16K.</sub>

The three lower bands are flat, and the activations are a sliver at 1K tokens and most
of the bar at 16K. The two groups answer different questions. Weights, gradients and
optimizer state decide whether a model fits at all. Activations decide how long a
sequence you can afford once it does.

## The same terms measured

[`02_measuring_memory_for_real.ipynb`](02_measuring_memory_for_real.ipynb) stops
trusting the formula. It builds a 1.24B-parameter Llama-shaped model, runs
four training steps, and records snapshots of the memory allocator throughout.
Figure 4 shows the shape to expect from one step.

![Memory peaks where the forward pass ends](../assets/diagrams/memory-timeline.svg)

<sub><b>Figure 4.</b> Expected memory during one training step. The floor is the model state, which is allocated once. Activations stack on top of it layer by layer through the forward pass and are freed through the backward pass, so memory peaks where the forward pass ends.</sub>

Figure 5 is the measurement, and the expected shape repeats in every step.

![Measured memory over four steps](../assets/results/01-the-memory-wall/02_measuring_memory_for_real-2.png)

<sub><b>Figure 5.</b> Measured GPU memory over the first four training steps of the 1.24B-parameter model on this machine. The bands are weights, optimizer state, activations and gradients, and the vertical lines mark where a forward pass ends and where an optimizer step begins. Activations peak at the end of every forward pass, and the peak of 44 GB is above the 20 GB of model state.</sub>

Three things are visible in each step.

- The weights form a flat floor from the start. The optimizer state joins it after the
  first step and never leaves.
- Activations climb through the forward pass and fall as the backward pass consumes
  them.
- Gradients appear during the backward pass and are released by the optimizer step.

The formula undercounts the peak. The notebook trains in fp32, which is also 16 bytes
per parameter: 4 for the weights, 4 for the gradients and 8 for Adam. For
1.24B parameters that is 20 GB of model state. The measured peak
is 44 GB. The rest is activations and allocator overhead, which the formula
does not cover.

## Two ways to share the work

Once a model, or the batch it trains on, is too big for one GPU, the work has to be
shared between many. There are two basic ways to do it, and everything after this page
is built from them. **Data parallelism** splits the batch and gives every GPU a full
copy of the model. **Model parallelism** splits the model itself. The table compares
them on the same three attributes.

|  | What is split | What each GPU holds | What it mainly fixes |
|---|---|---|---|
| Data parallelism | the batch | a full copy of the model | time, by processing more data in each step |
| Model parallelism | the model itself | one part of the model | memory, because no GPU holds all of it |

[Data parallelism](../04-data-parallelism/) comes first because it leaves the model
alone. [ZeRO](../05-zero-and-fsdp/) then removes the copies it wastes. Model parallelism
has several forms, and [tensor parallelism](../06-tensor-parallelism/) is the first of
them. Training the largest models uses both kinds at once.

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> A 3B-parameter model is trained with AdamW in mixed precision. How much memory does the model state take, before activations?</summary>

The model state takes 16 bytes per parameter: 3 x 16 = 48 GB. That is 6 GB of weights, 6 GB of gradients and 36 GB of optimizer state.

</details>

<details>
<summary><b>2.</b> Inference on the same model needs far less memory than training. Name everything that training holds and inference does not.</summary>

Training holds gradients, the optimizer state, and the activations kept for the backward pass. Inference keeps only the weights and the activations of the layer it is on.

</details>

<details>
<summary><b>3.</b> Memory peaks at the end of the forward pass, not during the optimizer step. Why?</summary>

At the end of the forward pass every activation has been produced and none has been released. The backward pass frees them as it goes, so by the optimizer step they are gone.

</details>

<details>
<summary><b>4.</b> You double the sequence length and activation memory more than doubles. Which part of the model is responsible?</summary>

Attention is responsible. Its scores compare every token with every other token, so they grow with the square of the sequence length.

</details>

<details>
<summary><b>5.</b> Find the flaw: "The formula says 20 GB and the profiler says 46 GB, so the formula must be missing a factor of two."</summary>

The formula covers the model state only. The difference is activations, which depend on batch size and sequence length, plus allocator overhead. It is not a constant factor.

</details>

## What to remember

- Mixed-precision AdamW costs 16 bytes per parameter. The weights are 2 of them.
- Weights, gradients and optimizer state are fixed by the model size.
- Activations are set by batch size and sequence length, and are the only term you can
  trade away.
- The peak sits at the end of the forward pass. On this machine a model with
  20 GB of model state peaked at 44 GB, and a measured peak is always
  above the formula.

These results say which remedy fits which problem. When the activations are too large,
a smaller batch or a shorter sequence helps, and so do the techniques in
[recompute and accumulate](../02-recompute-and-accumulate/). When the model state alone
exceeds one GPU, nothing done on that GPU helps, and the state has to be spread over
several. Multiply the parameter count by 16 bytes before any run, and treat the answer
as a lower bound.
