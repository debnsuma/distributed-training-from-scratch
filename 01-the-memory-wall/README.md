# The memory wall

![In plain words: Training does not just store the model. For every number in the model it also keeps a gradient and the optimizer's notes, plus the scratch work of every layer.](../assets/callouts/01-the-memory-wall-plain-words.svg)

An A100 has 80 GB. Llama-3 8B is 16 GB of weights in bf16. It should fit five times
over, and it runs out of memory before the first optimizer step.

![Training an 8B model needs 128 GB](../assets/diagrams/memory-wall.svg)

## Skill map

What this module teaches, one line per skill. Rate yourself on each before you
start and again at the end: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | List the four things a training step holds in memory |
| 2 | Derive 16 bytes per parameter for mixed-precision AdamW |
| 3 | Say which terms depend on the model and which on the batch |
| 4 | Read a measured memory timeline and locate the peak |
| 5 | Explain why a measured peak is above the formula |

## What a training step keeps

Training is a forward pass, a backward pass and an optimizer step, and each of them
leaves something in memory.

![One training step holds three kinds of memory](../assets/diagrams/training-step.svg)

- The **forward pass** produces activations. They cannot be freed, because the backward
  pass needs every one of them to compute gradients. This is why training needs more
  memory than inference.
- The **backward pass** produces one gradient per parameter.
- The **optimizer** keeps its own state. For Adam that is two running averages per
  parameter, plus a full-precision copy of the weights when training in mixed precision.

## Sixteen bytes per parameter

In mixed precision the weights and gradients are bf16 and the optimizer works in fp32.

| What | Precision | Bytes per parameter |
|---|---|---|
| Weights | bf16 | 2 |
| Gradients | bf16 | 2 |
| Master copy of the weights | fp32 | 4 |
| Adam momentum | fp32 | 4 |
| Adam variance | fp32 | 4 |
| **Total** | | **16** |

Multiply by the parameter count and the surprise goes away. Eight billion parameters
times sixteen bytes is 128 GB, before a single activation.

These terms depend on the parameter count and nothing else. Batch size does not change
them. Sequence length does not change them. The only way to make them smaller on one
GPU is a smaller model.

The same multiplication for four model sizes. The last column is for a setup that also
keeps a full-precision buffer to add gradients up in, which costs four more bytes per
parameter.

| Parameters | At 16 bytes each | At 20 bytes each |
|---|---|---|
| 1 billion | 16 GB | 20 GB |
| 7 billion | 112 GB | 140 GB |
| 70 billion | 1,120 GB | 1,400 GB |
| 405 billion | 6,480 GB | 8,100 GB |

Three released models, for scale:

| Model | Kind | Parameters | Model state at 16 bytes | 80 GB cards for the state alone |
|---|---|---|---|---|
| Llama 3.1 405B | dense | 405B | 6.5 TB | 81 |
| GLM-4.6 | mixture of experts | 357B | 5.7 TB | 71 |
| DeepSeek-V3 | mixture of experts | 671B | 10.7 TB | 134 |

A mixture-of-experts model sends each token through only a few of its many small
feed-forward networks, so DeepSeek-V3 uses about 37B of its 671B parameters per token.
That makes it cheaper to compute. It does not make it cheaper to hold: every parameter
still needs its weights, gradient and optimizer state. Memory follows the total.

Activations are the opposite. They grow with batch size and sequence length, and the
attention scores grow with the square of the sequence length.

### Counting the activations of one attention layer

Write `b` for the batch size, `s` for the number of tokens, `h` for the hidden size.
Count what one attention layer leaves in memory, at two bytes per value.

| Tensor | Values | Bytes |
|---|---|---|
| The input, the queries, keys and values, and the output | 5 tensors of `b x s x h` | `10 b s h` |
| The score table and the attention weights made from it | 2 tensors of `b x heads x s x s` | `4 heads b s^2` |
| A dropout mask, one byte per value | `b x s x h` | `b s h` |
| **Total** | | **`11 b s h + 4 heads b s^2`** |

Put numbers in: 8 sequences of 4,096 tokens, a hidden size of 4,096 and 32 heads.

```text
11 b s h          = 11 x 8 x 4096 x 4096        = 1.5 GB
4 heads b s^2     = 4 x 32 x 8 x 4096 x 4096    = 17.2 GB
```

The second line is the one with the square in it, and it is already the larger. Double
the sequence length and the first line doubles while the second grows fourfold. A fused
attention kernel that never writes the score table to memory avoids the second term,
which is one reason such kernels exist.

## Notebook 1, the four terms computed

[`01_memory_anatomy_of_an_llm.ipynb`](01_memory_anatomy_of_an_llm.ipynb) counts the
parameters of a transformer from its shape, turns the count into the four memory terms,
and plots them against sequence length for the 8B, 70B and 405B Llama configurations.

![Memory against sequence length](../assets/results/01-the-memory-wall/01_memory_anatomy_of_an_llm-1.png)

The three lower bands are flat. The activations are a sliver at 1K tokens and most of
the bar at 16K. Parameters, gradients and optimizer state decide whether a model fits at
all. Activations decide how long a sequence you can afford once it does.

## Notebook 2, the same thing measured

[`02_measuring_memory_for_real.ipynb`](02_measuring_memory_for_real.ipynb) stops
trusting the formula. It builds a 1.24B-parameter Llama-shaped model, runs
four training steps, and records allocator snapshots throughout.

![Memory peaks where the forward pass ends](../assets/diagrams/memory-timeline.svg)

![Measured memory over four steps](../assets/results/01-the-memory-wall/02_measuring_memory_for_real-2.png)

The shape repeats every step.

- A flat floor of weights from the start. The optimizer state joins it after the first
  step and never leaves.
- Activations climb through the forward pass and fall as the backward pass consumes
  them.
- Gradients appear during the backward pass and are released by the optimizer step.

The notebook trains in fp32, which is also 16 bytes per parameter: 4 for the weights,
4 for the gradients and 8 for Adam. For 1.24B parameters that is
20 GB of model state. The measured peak is 44 GB. The rest is
activations and allocator overhead.

## Two ways to share the work

Once a model, or the batch it trains on, is too big for one GPU, the work has to be
shared between many. There are two basic ways to do it, and everything after this
module is built from them.

|  | What is split | What each GPU holds | What it mainly fixes |
|---|---|---|---|
| **Data parallelism** | the batch | a full copy of the model | time, by processing more data in each step |
| **Model parallelism** | the model itself | one part of the model | memory, because no GPU holds all of it |

[Data parallelism](../04-data-parallelism/) comes first because it leaves the model
alone. [ZeRO](../05-zero-and-fsdp/) then removes the copies it wastes. Model parallelism
has several forms, and [tensor parallelism](../06-tensor-parallelism/) is the first of
them. Training the largest models uses both kinds at once.

## Test yourself

Answer each one out loud or on paper before you open it. A question you cannot
answer points at the section to read again.

<details>
<summary><b>1.</b> A 3B-parameter model is trained with AdamW in mixed precision. How much memory does the model state take, before activations?</summary>

16 bytes per parameter: 3 x 16 = 48 GB. That is 6 GB of weights, 6 GB of gradients and 36 GB of optimizer state.

</details>

<details>
<summary><b>2.</b> Inference on the same model needs far less memory than training. Name everything that training holds and inference does not.</summary>

Gradients, the optimizer state, and activations kept for the backward pass. Inference keeps only the weights and the activations of the layer it is on.

</details>

<details>
<summary><b>3.</b> Memory peaks at the end of the forward pass, not during the optimizer step. Why?</summary>

Every activation has been produced and none has been released. The backward pass frees them as it goes, so by the optimizer step they are gone.

</details>

<details>
<summary><b>4.</b> You double the sequence length and activation memory more than doubles. Which part of the model is responsible?</summary>

Attention. Its scores compare every token with every other, so they grow with the square of the sequence length.

</details>

<details>
<summary><b>5.</b> Find the flaw: "The formula says 20 GB and the profiler says 46 GB, so the formula must be missing a factor of two."</summary>

The formula covers model state only. The difference is activations, which depend on batch and sequence length, plus allocator overhead. It is not a constant factor.

</details>

## What to remember

- Mixed-precision AdamW costs 16 bytes per parameter. The weights are 2 of them.
- Weights, gradients and optimizer state are fixed by the model size.
- Activations are set by batch size and sequence length, and are the only term you can
  trade away.
- The peak sits at the end of the forward pass. A measured peak is always above the
  formula.
