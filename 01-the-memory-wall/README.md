# The memory wall

An A100 has 80 GB. Llama-3 8B is 16 GB of weights in bf16. It should fit five times
over, and it runs out of memory before the first optimizer step.

![Training an 8B model needs 128 GB](../assets/diagrams/memory-wall.png)

## What a training step keeps

Training is a forward pass, a backward pass and an optimizer step, and each of them
leaves something in memory.

![One training step holds three kinds of memory](../assets/diagrams/training-step.png)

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

Activations are the opposite. They grow with batch size and sequence length, and the
attention scores grow with the square of the sequence length.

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

![Memory peaks where the forward pass ends](../assets/diagrams/memory-timeline.png)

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

## What to remember

- Mixed-precision AdamW costs 16 bytes per parameter. The weights are 2 of them.
- Weights, gradients and optimizer state are fixed by the model size.
- Activations are set by batch size and sequence length, and are the only term you can
  trade away.
- The peak sits at the end of the forward pass. A measured peak is always above the
  formula.
