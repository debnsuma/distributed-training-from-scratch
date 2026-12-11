# ZeRO and FSDP

Data parallelism puts a complete copy of everything on every GPU. With eight GPUs that
is eight identical sets of weights and eight identical optimizers. Seven of them are
redundant.

![ZeRO removes the copies one state at a time](../assets/diagrams/zero-memory.png)

ZeRO, the Zero Redundancy Optimizer, removes those copies. This module builds it by
hand, then uses the two libraries that ship it: DeepSpeed, and PyTorch's own FSDP.

## What data parallelism wastes

Training in mixed precision with Adam costs 16 bytes per parameter.

| State | Bytes per parameter |
|---|---|
| Weights, bf16 | 2 |
| Gradients, bf16 | 2 |
| Optimizer: fp32 master weights, momentum and variance | 12 |

The optimizer state alone is three times the size of the weights and gradients put
together. For an 8B model the total is 128 GB, and under data parallelism every GPU
holds all of it.

Each GPU only processes its own slice of the data, yet it carries the full model state.
That leaves little room for activations, and activation memory is what limits the batch
size.

## The observation

A GPU does not need every model state all the time.

- **Weights** are needed in full only while the layer they belong to is running, forward
  or backward.
- **Gradients** are needed in full only until the optimizer has consumed them.
- **Optimizer state** is needed only during the optimizer step.

Between those moments there is no reason for every GPU to keep its own full copy. So
the state is partitioned, or **sharded**. With `N` GPUs, each one permanently stores
about `1/N` of a state. When the full version is needed, the GPUs rebuild it over the
network, use it, and discard it.

One thing does not change. Every GPU still runs the forward and backward pass over the
entire model on its own slice of data. ZeRO does not divide the computation. It only
changes where the state lives between computations. That makes it a memory optimization
layered on data parallelism, not a new kind of parallelism.

## Two collectives

Sharding needs two operations, and together they are an operation data parallelism
already uses.

![all-reduce = reduce-scatter + all-gather](../assets/diagrams/allreduce-identity.png)

- **Reduce-scatter** sums a tensor across all GPUs, like an all-reduce, but each GPU
  receives only its own slice of the sum.
- **All-gather** is the reverse. Each GPU contributes its slice and every GPU ends with
  the whole tensor.

An all-reduce is exactly a reduce-scatter followed by an all-gather. ZeRO uses the two
halves separately and puts work between them.

## ZeRO-1, shard the optimizer state

The optimizer state is the largest of the three, so it goes first. Weights and
gradients stay replicated.

![ZeRO-1 shards the optimizer state](../assets/diagrams/zero-1.png)

1. **Forward and backward** run as usual. Every GPU has the full weights and computes
   the full gradient.
2. **Reduce-scatter.** The gradients are summed across GPUs, and each GPU receives only
   the slice that matches the optimizer state it owns.
3. **Optimizer step.** Each GPU updates its own slice of the weights.
4. **All-gather.** Each GPU now holds one fresh slice and stale values everywhere else.
   The fresh slices are shared, and every GPU has the full updated weights again.

The communication is the same as plain data parallelism. An all-reduce was already a
reduce-scatter and an all-gather. ZeRO-1 runs the same two halves and puts the optimizer
step in the middle.

## ZeRO-2, shard the gradients too

In ZeRO-1 every GPU still holds the full gradient. But once a gradient has been
reduce-scattered, a GPU has no use for the parts it does not own.

![ZeRO-2 drops the gradients it does not own](../assets/diagrams/zero-2.png)

ZeRO-2 discards them immediately. Nothing else changes: the same reduce-scatter, the
same optimizer step, the same all-gather. The saving comes from freeing memory earlier,
not from any new communication.

Because it costs nothing extra and saves more, ZeRO-2 is the better default of the two.

## ZeRO-3, shard the weights

The last copy is the weights themselves. ZeRO-3 shards those, so at rest no GPU holds
the model.

![ZeRO-3 borrows each layer then gives it back](../assets/diagrams/zero-3.png)

That changes the forward pass, which until now needed no special handling. Before a
layer can run, its full weights have to be rebuilt.

![ZeRO-3, one layer at a time](../assets/diagrams/zero-3.gif)

- **Forward.** For each layer: all-gather its weights, compute, then free the gathered
  copy and keep only the local shard.
- **Backward.** The same again in reverse, because differentiating a layer needs its
  full weights too. After the gradient is computed it is reduce-scattered, exactly as in
  ZeRO-2.
- **Optimizer step.** Each GPU updates its shard. There is no all-gather afterwards,
  because the weights are meant to stay sharded.

At any instant a GPU holds its own shard of everything, plus the full weights of the one
layer it is working on. That is what lets ZeRO-3 train a model that would not fit on any
single GPU.

## What each stage costs

With `P` parameters on `N` GPUs:

| Stage | Weights | Gradients | Optimizer | Bytes per GPU | Parameter passes per step |
|---|---|---|---|---|---|
| Baseline | 2P | 2P | 12P | 16P | 2 |
| ZeRO-1 | 2P | 2P | 12P / N | 4P + 12P / N | 2 |
| ZeRO-2 | 2P | 2P / N | 12P / N | 2P + 14P / N | 2 |
| ZeRO-3 | 2P / N | 2P / N | 12P / N | 16P / N | 3 |

The last column counts how many times the parameters cross the network in one step. The
first three stages move them twice. ZeRO-3 moves them three times: a gather going
forward, a gather going backward, and the reduce-scatter. It also issues a collective
per layer, not one per step, so it is far more sensitive to the speed of the
interconnect.

![An 8B model against an 80 GB card](../assets/results/05-zero-and-fsdp/01_zero_from_scratch-2.png)

ZeRO-1 and ZeRO-2 flatten out, because every GPU still holds the full weights. Only
ZeRO-3 keeps falling as GPUs are added.

## Hiding the communication

Run naively, every collective leaves the GPU waiting.

![ZeRO-3 pays for its memory in network time](../assets/diagrams/zero-overlap.png)

For ZeRO-1 and ZeRO-2 the opportunity is the same one data parallelism uses. Gradients
appear last layer first, so each layer's reduce-scatter can start while earlier layers
are still being differentiated.

ZeRO-3 has more to hide and more ways to hide it. The all-gather for the next layer can
be issued while the current layer is still computing, which is called **prefetching**.
Even so, with a collective before every layer in both directions, some stalling is
usually left unless the interconnect is fast compared with one layer's compute.

One more option trades memory back for time. A layer's gathered weights can be kept
after the forward pass instead of freed, so the backward pass does not have to gather
them again.

## Notebook 1, ZeRO from scratch

[`01_zero_from_scratch.ipynb`](01_zero_from_scratch.ipynb) trains a transformer with
exactly 260 parameters four ways, on real GPUs, with the collectives from
`torch.distributed`.

The baseline loop is the starting point:

```python
for name, p in model.named_parameters():
    averaged = all_reduce(p.grad)                 # everyone gets everything
    p.data = adam[name].step(averaged).clone()    # everyone updates everything
```

ZeRO-1 changes three lines of it:

```python
adam = {name: Adam(my_slice(p)) for name, p in model.named_parameters()}   # only my 1/N

for name, p in model.named_parameters():
    mine = reduce_scatter(p.grad)                 # my slice of the average
    updated = adam[name].step(mine)               # update only what I own
    p.data = all_gather(updated, p.shape)         # rebuild the full weights
```

ZeRO-2 moves the reduce-scatter into a gradient hook, so it fires during the backward
pass and the full gradient is dropped at once. ZeRO-3 keeps the weights sharded and
wraps every unit in a gather and a flush.

What one GPU held, measured on two ranks, counting 2 bytes per weight and gradient and
4 bytes per optimizer tensor:

| stage | weights | gradients | optimizer | bytes per GPU | passes over the network |
|---|---|---|---|---|---|
| Baseline | 520 | 520 | 3120 | 4160 | 2 |
| ZeRO-1 | 520 | 520 | 1560 | 2600 | 2 |
| ZeRO-2 | 520 | 260 | 1560 | 2340 | 2 |
| ZeRO-3 | 260 | 260 | 1560 | 2080 | 3 |

![Bytes held and parameter passes, measured](../assets/results/05-zero-and-fsdp/01_zero_from_scratch-1.png)

The baseline is 16 bytes per parameter, 4,160 bytes for 260 parameters. With two ranks
every sharded term is halved, which is the formula above with `N = 2`.

The notebook also checks the property that matters most. All four runs take the same
Adam steps on the same data, and they finish with the same weights. Sharding changes
where the numbers are stored. It does not change the numbers.

## Notebook 2, ZeRO with DeepSpeed

[`02_zero_with_deepspeed.ipynb`](02_zero_with_deepspeed.ipynb) uses the library ZeRO
shipped in. The stage is one integer in a config dictionary, and the training loop does
not change between stages.

```python
config = {
    "train_micro_batch_size_per_gpu": BATCH,
    "optimizer": {"type": "AdamW", "params": {"lr": 1e-4, "torch_adam": True}},
    "bf16": {"enabled": True},
    "zero_optimization": {"stage": STAGE},
}
engine, *_ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)

loss = engine(tokens)
engine.backward(loss)
engine.step()
```

A 1.04B-parameter GPT on 8 GPUs, measured:

| stage | peak GB per GPU | memory saved | ms per step |
|---|---|---|---|
| Stage 0 | 23.3 | 0% | 175 |
| Stage 1 | 6.3 | 73% | 88 |
| Stage 2 | 5.9 | 75% | 92 |
| Stage 3 | 5.2 | 78% | 239 |

![Memory, step time and loss for each stage](../assets/results/05-zero-and-fsdp/02_zero_with_deepspeed-1.png)

- **Stage 0 to stage 1** is the big drop. The optimizer state was most of the memory.
- **Stage 1 to stage 2** saves a little more and costs nothing in step time.
- **Stage 3** holds the least and is 2.6x slower per step than stage 2. That is
  the extra gathers, in milliseconds.

Stages 1 and 2 are also faster than stage 0 here. In stage 0 every GPU runs the
optimizer over the whole model. Sharded, each one updates only its own slice.

The loss curves track each other across all four.

Stage 3 needs one setting to do its job. `stage3_max_live_parameters` caps how many
gathered parameters may be alive at once. At its default of one billion, DeepSpeed would
keep this whole model gathered and save nothing.

## Notebook 3, FSDP

[`03_fsdp.ipynb`](03_fsdp.ipynb) does the same with PyTorch alone. Fully Sharded Data
Parallel is PyTorch's implementation of ZeRO-3.

![FSDP shards the model one unit at a time](../assets/diagrams/fsdp-units.png)

FSDP does not shard the model as one long vector. It cuts it into **units**, usually one
transformer block each, and gathers, uses and frees each unit on its own. Peak memory is
then a GPU's own shard of everything plus the largest single unit.

```python
for block in model.blocks:
    fully_shard(block)        # one unit per block
fully_shard(model)            # whatever is left: embeddings and head

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
```

There is no engine. The optimizer is an ordinary `AdamW`. It is handed sharded
parameters, so its momentum and variance come out sharded too.

The same GPT on 8 GPUs:

| mode | weights stored per GPU | peak GB per GPU | ms per step |
|---|---|---|---|
| DDP | 1041M | 23.3 | 150 |
| FSDP | 130M | 5.4 | 112 |
| FSDP, keep after forward | 130M | 8.9 | 93 |

![Memory, step time and loss under DDP and FSDP](../assets/results/05-zero-and-fsdp/03_fsdp-1.png)

FSDP stores 1/8 of the weights on each GPU and uses 77% less peak memory
than DDP, with the same loss curve.

The third row sets `reshard_after_forward=False`, which keeps each unit's gathered
weights until the backward pass has used them. It costs memory and saves one gather per
unit. That is the trade from the section on hiding communication, as a single flag.

FSDP is not slower than DDP on this machine, even though it communicates more. The GPUs
here are joined by NVLink, where gathering one block is quick next to the math. On a
slower interconnect the order can reverse.

## Choosing a stage

| Situation | Use |
|---|---|
| Model state and activations fit comfortably | Plain data parallelism |
| Weights fit, optimizer state does not | ZeRO-2 |
| You want memory back for a larger batch | ZeRO-2 |
| The weights do not fit on one GPU | ZeRO-3 or FSDP |

Memory freed by ZeRO can be spent on a larger batch per GPU, which can shorten training.
But a larger batch also means more compute per step, and ZeRO-3 adds communication on
top. Whether the trade is worth it depends on the model, the batch and the wire, so it
is something to measure.

## What to remember

- ZeRO is data parallelism with the redundant copies removed. Every GPU still computes
  the whole model.
- ZeRO-1 shards the optimizer state. All-reduce becomes reduce-scatter, optimizer step,
  all-gather, with the same bytes on the wire.
- ZeRO-2 also frees the gradients a GPU does not own. Same communication, more saved.
- ZeRO-3 also shards the weights. Each layer is gathered, used and freed, forward and
  backward. Memory falls as `1/N` and communication rises by half.
- FSDP is ZeRO-3 in PyTorch, applied one unit at a time.
- Use ZeRO-3 only when the weights themselves do not fit.
