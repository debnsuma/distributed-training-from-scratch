# ZeRO and FSDP

![In plain words: Eight students each carry the whole textbook. ZeRO tears it into eight parts, one per student, and a chapter is passed around only when somebody needs to read it.](../assets/callouts/05-zero-and-fsdp-plain-words.svg)

Data parallelism keeps a full copy of the weights, the gradients and the optimizer state
on every GPU, so adding GPUs adds no room for a larger model. The Zero Redundancy
Optimizer (ZeRO) cuts that state into one piece per GPU and rebuilds a full copy over
the network only while it is needed. Figure 1 shows what each of its three
stages removes. On this machine, a 1.04B-parameter GPT on 8 GPUs peaks
at 23.3 GB per GPU without ZeRO and at 5.2 GB
with ZeRO-3, and the ZeRO-3 step is 2.6x slower than the ZeRO-2 step.

![ZeRO removes the copies one state at a time](../assets/diagrams/zero-memory.svg)

<sub><b>Figure 1.</b> Model state held by each of 8 GPUs for an 8B-parameter model, drawn to scale and split into weights, gradients and optimizer state. Plain data parallelism holds 128 GB per GPU, more than one 80 GB GPU has. ZeRO-1 shards the optimizer state and holds 44 GB, ZeRO-2 also shards the gradients and holds 30 GB, and ZeRO-3 also shards the weights and holds 16 GB.</sub>

This page builds ZeRO by hand and then uses the two libraries that ship it: DeepSpeed,
and Fully Sharded Data Parallel (FSDP) in PyTorch.

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Explain the redundancy in data parallelism that ZeRO removes |
| 2 | Say what each ZeRO stage shards and what it leaves replicated |
| 3 | Write the three stages with reduce-scatter and all-gather |
| 4 | Work out bytes per GPU and network passes per step for any stage |
| 5 | Run each stage with DeepSpeed from a config file and read its settings |
| 6 | Apply FSDP to a model and choose its units |
| 7 | Choose a stage for a given model and set of GPUs |

## What data parallelism wastes

Under data parallelism every GPU holds the full model state, and all but one copy is
redundant. Training in mixed precision with Adam costs 16 bytes per parameter. The table
splits those bytes by state.

| State | Bytes per parameter |
|---|---|
| Weights, bf16 | 2 |
| Gradients, bf16 | 2 |
| Optimizer: fp32 master weights, momentum and variance | 12 |

The optimizer state alone is three times the size of the weights and gradients put
together. For an 8B-parameter model the total is 128 GB, and under data parallelism
every GPU holds all of it. Each GPU processes only its own slice of the data, yet it
carries the full model state. That leaves little room for activations, and activation
memory limits the batch size.

ZeRO shards the model state and leaves activations alone, for a reason. The model state
is identical on every GPU, so all but one copy is waste. Activations are not copies.
Each GPU runs a different slice of the data, so its activations are its own and no other
GPU has them to share.

## When each state is needed

A GPU does not need every model state all the time. Each state is needed in full only
for part of a step.

- **Weights:** A layer needs its full weights only while it runs, forward or backward.
- **Gradients:** The full gradient is needed only until the optimizer consumes it.
- **Optimizer state:** It is needed only during the optimizer step.

Between those moments no GPU has a reason to keep its own full copy. So the state is
partitioned, or **sharded**, as Figure 2 shows. With `N` GPUs, each one
permanently stores about `1/N` of a state. When the full version is needed, the GPUs
rebuild it over the network, use it, and discard it.

![Sharding cuts every tensor into one piece per GPU](../assets/diagrams/zero-partition.svg)

<sub><b>Figure 2.</b> Sharding on 2 GPUs, for the 260-parameter model of the worked example. The top row is the whole model, block by block. Each GPU stores half of every tensor, 130 parameters in all, and no GPU stores a tensor whole.</sub>

The computation does not change. Every GPU still runs the forward pass and the backward
pass over the entire model on its own slice of data. ZeRO does not divide the
computation. It changes where the state lives between computations. That makes it a
memory optimization layered on data parallelism and not a new kind of parallelism.

## Two collectives

Sharding needs two collectives, and together they equal the all-reduce data parallelism
already uses. Figure 3 shows the two halves.

![all-reduce = reduce-scatter + all-gather](../assets/diagrams/allreduce-identity.svg)

<sub><b>Figure 3.</b> An all-reduce on four ranks, split into its two halves. A reduce-scatter sums the buffers and leaves each rank with one slice of the sum, for half the bytes. An all-gather then shares the slices, so every rank holds every sum. A rank that needs only its own slice can stop after the first half.</sub>

- **Reduce-scatter:** It sums a tensor across all GPUs, like an all-reduce, but each GPU
  receives only its own slice of the sum.
- **All-gather:** It is the reverse. Each GPU contributes its slice, and every GPU ends
  with the whole tensor.

An all-reduce is a reduce-scatter followed by an all-gather. ZeRO uses the two halves
separately and puts work between them.

## ZeRO-1, shard the optimizer state

ZeRO-1 shards the optimizer state and keeps the weights and gradients replicated. The
optimizer state is the largest of the three states, so it goes first.
Figure 4 follows one GPU through a step, and the list below names the four parts.

![ZeRO-1 shards the optimizer state](../assets/diagrams/zero-1.svg)

<sub><b>Figure 4.</b> What one GPU holds through a ZeRO-1 step. The weights and the gradients are held in full, and the optimizer state is always a shard. A reduce-scatter after the backward pass delivers the slice of the gradient this GPU owns, and an all-gather after the optimizer step rebuilds the full weights. Amber marks the two collectives.</sub>

1. **Forward and backward:** Both run as usual. Every GPU has the full weights and
   computes the full gradient.
2. **Reduce-scatter:** The gradients are summed across GPUs, and each GPU receives only
   the slice that matches the optimizer state it owns.
3. **Optimizer step:** Each GPU updates its own slice of the weights.
4. **All-gather:** Each GPU holds one fresh slice and stale values everywhere else. The
   fresh slices are shared, and every GPU has the full updated weights again.

The communication is the same as in plain data parallelism. An all-reduce was already a
reduce-scatter and an all-gather. ZeRO-1 runs the same two halves and puts the optimizer
step in the middle.

## ZeRO-2, shard the gradients too

ZeRO-2 also drops the parts of the gradient a GPU does not own. In ZeRO-1 every GPU
holds the full gradient until the backward pass is over. Once a gradient has been
reduce-scattered, a GPU has no use for the parts it does not own, and ZeRO-2 discards
them immediately, as Figure 5 shows.

![ZeRO-2 drops the gradients it does not own](../assets/diagrams/zero-2.svg)

<sub><b>Figure 5.</b> What one GPU holds through a ZeRO-2 step. The weights are held in full. The gradient shrinks to this GPU's slice as soon as it is reduce-scattered, and the optimizer state is always a shard. The collectives are the same two as in ZeRO-1.</sub>

Nothing else changes: the same reduce-scatter, the same optimizer step, the same
all-gather. The saving comes from freeing memory earlier and not from any new
communication. ZeRO-2 costs nothing extra and saves more, so it is the better default of
the two.

## ZeRO-3, shard the weights

ZeRO-3 shards the weights too, so at rest no GPU holds the model. That changes the
forward pass, which until now needed no special handling. Before a layer can run, its
full weights have to be rebuilt, as Figure 6 shows.

![ZeRO-3 borrows each layer then gives it back](../assets/diagrams/zero-3.svg)

<sub><b>Figure 6.</b> What one GPU holds through a ZeRO-3 step. At rest it holds only shards of the weights, the gradients and the optimizer state. An all-gather rebuilds the full weights of one layer for the forward pass and again for the backward pass, and a reduce-scatter returns the gradient to a shard. The full bars are one layer at a time, never the whole model.</sub>

Figure 7 animates the same step, and the list names what happens in each
phase.

![ZeRO-3, one layer at a time](../assets/diagrams/zero-3.gif)

<sub><b>Figure 7.</b> ZeRO-3 running a model one layer at a time. The weights of each layer are all-gathered, used and freed, first in the forward pass and again in the backward pass. Only the layer in use is ever held in full.</sub>

- **Forward:** For each layer, the GPU all-gathers the weights, computes, then frees the
  gathered copy and keeps only its local shard.
- **Backward:** The same happens in reverse, because differentiating a layer needs its
  full weights too. Each gradient is reduce-scattered once it is computed, as in ZeRO-2.
- **Optimizer step:** Each GPU updates its shard. No all-gather follows, because the
  weights stay sharded.

At any instant a GPU holds its own shard of everything, plus the full weights of the one
layer it is working on. That lets ZeRO-3 train a model that does not fit on any single
GPU.

## What each stage costs

Each stage saves more memory, and only ZeRO-3 pays for it with more communication. The
table gives both for `P` parameters on `N` GPUs. The last column counts how many times
the parameters cross the network in one step.

| Stage | Weights | Gradients | Optimizer | Bytes per GPU | Parameter passes per step |
|---|---|---|---|---|---|
| Baseline | 2P | 2P | 12P | 16P | 2 |
| ZeRO-1 | 2P | 2P | 12P / N | 4P + 12P / N | 2 |
| ZeRO-2 | 2P | 2P / N | 12P / N | 2P + 14P / N | 2 |
| ZeRO-3 | 2P / N | 2P / N | 12P / N | 16P / N | 3 |

The baseline, ZeRO-1 and ZeRO-2 move the parameters twice per step. ZeRO-3 moves them
three times: a gather going forward, a gather going backward, and the reduce-scatter. It
also issues a collective per layer and not one per step, so it is far more sensitive to
the speed of the network between the GPUs.

Figure 8 plots the bytes-per-GPU column as GPUs are added. ZeRO-1 and ZeRO-2
flatten out, because every GPU still holds the full weights. Only ZeRO-3 keeps falling.

![An 8B model against an 80 GB GPU](../assets/results/05-zero-and-fsdp/01_zero_from_scratch-2.png)

<sub><b>Figure 8.</b> Model state per GPU for an 8B-parameter model on 1 to 64 GPUs, computed from the formulas in the table. The dashed line is the memory of one 80 GB GPU. The baseline never fits. ZeRO-1 and ZeRO-2 fit from a few GPUs on and then level off, and only ZeRO-3 keeps falling as GPUs are added.</sub>

## Hiding the communication

A collective that runs on its own leaves the GPU waiting, so each stage tries to run its
collectives underneath computation. Figure 9 shows how much each stage has
to hide.

![ZeRO-3 pays for its memory in network time](../assets/diagrams/zero-overlap.svg)

<sub><b>Figure 9.</b> One step on a three-layer model, with compute on the upper lane and the network, in amber, on the lower lane. Under ZeRO-1 and ZeRO-2 the network works only during the backward pass, where each reduce-scatter overlaps the next layer's math. Under ZeRO-3 a gather precedes every layer in both directions, so the network is busy for the whole step and the math waits for it.</sub>

For ZeRO-1 and ZeRO-2 the opportunity is the one data parallelism uses. Gradients appear
last layer first, so each layer's reduce-scatter can start while earlier layers are
still being differentiated.

ZeRO-3 has more to hide and more ways to hide it. The all-gather for the next layer can
be issued while the current layer is still computing, which is called **prefetching**.
Even so, with a collective before every layer in both directions, some stalling usually
remains unless the network is fast compared with the compute of one layer. One more
option trades memory back for time. The gathered weights of a layer can be kept after
the forward pass and not freed, so the backward pass does not gather them again.

## Notebook 1, ZeRO from scratch

[`01_zero_from_scratch.ipynb`](01_zero_from_scratch.ipynb) builds every stage by hand on
a 260-parameter model and checks that all of them end with the same weights. The scripts
are in `src/zero/`, and each stage is one short file you can run directly:

```bash
cd 05-zero-and-fsdp/src/zero
uv run python -m torch.distributed.run --nproc_per_node 2 primitives.py
uv run python -m torch.distributed.run --nproc_per_node 2 zero1.py
```

### The collectives, on eight numbers

The notebook starts with `primitives.py`, which runs the collectives on vectors small
enough to check in your head. Rank 0 holds `[1, 2, 3, 4]` and rank 1 holds
`[10, 20, 30, 40]`. The table shows what each rank holds after each collective.

| After | Rank 0 holds | Rank 1 holds |
|---|---|---|
| all-reduce | `[11, 22, 33, 44]` | `[11, 22, 33, 44]` |
| reduce-scatter | `[11, 22]` | `[33, 44]` |
| all-gather of those | `[11, 22, 33, 44]` | `[11, 22, 33, 44]` |

The last two rows together give the first one. ZeRO is built on that identity.

### Four training loops

The notebook then trains a transformer with 260 parameters four ways. The baseline loop
is the starting point:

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

### One step, in numbers

`one_step.py` follows one tensor, the 4 by 4 query projection, through a ZeRO-1 step on
two GPUs. The values below are the ones it printed. The two ranks see different data, so
they compute different gradients:

```text
rank 0
    [ -0.0100,  -0.0190,   0.0147,   0.0143]
    [  0.0103,   0.0055,  -0.0121,  -0.0038]
    [ -0.0007,  -0.0067,  -0.0027,   0.0100]
    [ -0.0091,  -0.0074,   0.0123,   0.0042]
rank 1
    [  0.0013,   0.0048,   0.0111,  -0.0171]
    [ -0.0024,   0.0071,  -0.0039,  -0.0008]
    [ -0.0053,   0.0078,  -0.0136,   0.0111]
    [  0.0013,  -0.0066,  -0.0007,   0.0060]
```

The reduce-scatter averages them and gives each rank half of the result. Rank 0 receives
the top two rows, and rank 1 receives the bottom two. No rank ever holds the whole
average:

```text
rank 0: [-0.0044, -0.0071, 0.0129, -0.0014, 0.004, 0.0063, -0.008, -0.0023]
rank 1: [-0.003, 0.0005, -0.0081, 0.0106, -0.0039, -0.007, 0.0058, 0.0051]
```

Each rank runs Adam on its own eight weights. For rank 0's first weight the gradient is
-0.0044, and the weight moves from -0.3241 to
-0.3141. On the first step Adam moves every weight by almost exactly the
learning rate, 0.01, against the sign of its gradient. The all-gather then hands
both updated halves to both ranks, and the matrix is whole and identical everywhere
again. [`WALKTHROUGH.md`](WALKTHROUGH.md) works through all three stages this way.

### What each stage held

The table gives what one rank held in each run, measured on two ranks. It counts 2 bytes
per weight and gradient and 4 bytes per optimizer tensor.

| stage | weights | gradients | optimizer | bytes per GPU | passes over the network |
|---|---|---|---|---|---|
| Baseline | 520 | 520 | 3120 | 4160 | 2 |
| ZeRO-1 | 520 | 520 | 1560 | 2600 | 2 |
| ZeRO-2 | 520 | 260 | 1560 | 2340 | 2 |
| ZeRO-3 | 260 | 260 | 1560 | 2080 | 3 |

The baseline is 16 bytes per parameter, 4,160 bytes for 260 parameters. With two ranks
every sharded term is halved, which is the formula above with `N = 2`.
Figure 10 draws the same table.

![Bytes held and parameter passes, measured](../assets/results/05-zero-and-fsdp/01_zero_from_scratch-1.png)

<sub><b>Figure 10.</b> Measured on the 260-parameter model with two ranks. The left panel is the bytes one GPU holds in each run, split into weights, gradients and optimizer state. The right panel is how many times the parameters cross the network per step. Each stage holds less than the one before, and only ZeRO-3 adds a third pass.</sub>

The notebook also checks that sharding does not change the result. All four runs take
the same Adam steps on the same data, and they finish with the same weights. Sharding
changes where the numbers are stored. It does not change the numbers.

## Notebook 2, ZeRO with DeepSpeed

[`02_zero_with_deepspeed.ipynb`](02_zero_with_deepspeed.ipynb) runs every stage with
DeepSpeed, the library ZeRO shipped in, on a model of about a billion parameters.
The memory falls with each stage, and ZeRO-3 pays for its saving with a step 2.6x slower than ZeRO-2.

### Three calls change

`deepspeed.initialize` wraps the model and returns an engine, and the training loop
talks to the engine. The table maps each PyTorch call to its replacement.

| Plain PyTorch | DeepSpeed |
|---|---|
| `loss = model(x)` | `loss = engine(x)` |
| `loss.backward()` | `engine.backward(loss)` |
| `optimizer.step()` | `engine.step()` |

```python
parser = deepspeed.add_config_arguments(parser)      # adds --deepspeed_config
args = parser.parse_args()
engine, *_ = deepspeed.initialize(args=args, model=model, model_parameters=model.parameters())

loss = engine(tokens)
engine.backward(loss)
engine.step()
```

### The config file is the experiment

Everything else lives in a JSON file. `src/deepspeed/configs/` has six, identical apart
from the `zero_optimization` block. This is `zero3.json` in full:

```json
{
  "train_micro_batch_size_per_gpu": 4,
  "gradient_accumulation_steps": 1,
  "optimizer": {
    "type": "AdamW",
    "params": {
      "lr": 0.0001,
      "torch_adam": true
    }
  },
  "bf16": {
    "enabled": true
  },
  "steps_per_print": 1000000,
  "zero_optimization": {
    "stage": 3,
    "stage3_max_live_parameters": 100000000.0,
    "stage3_gather_16bit_weights_on_model_save": true
  }
}
```

The table explains each key of the `zero_optimization` block. The `stage` key selects
the ZeRO stage, and the keys that start with `stage3` apply to ZeRO-3 only.

| Key | Default | What it does |
|---|---|---|
| `stage` | 0 | 0 is plain data parallelism. 1 shards optimizer state, 2 adds gradients, 3 adds weights. |
| `overlap_comm` | false | Overlap the reduction of gradients with the backward pass. It keeps extra buffers, so it costs memory. |
| `contiguous_gradients` | true | Copy gradients into one contiguous buffer as they are produced, to avoid fragmentation. |
| `reduce_bucket_size` | 5e8 | Elements reduced in one collective. Smaller buckets use less memory and send more often. |
| `allgather_bucket_size` | 5e8 | The same limit for the all-gather after the optimizer step. |
| `stage3_max_live_parameters` | 1e9 | ZeRO-3 only. How many gathered parameters may stay resident before they are released. |
| `stage3_prefetch_bucket_size` | 5e7 | ZeRO-3 only. The buffer used to fetch upcoming layers ahead of time. |
| `stage3_param_persistence_threshold` | 1e5 | ZeRO-3 only. Tensors smaller than this are not sharded. |

`"torch_adam": true` tells DeepSpeed to use the Adam that ships with PyTorch. Its
default is a fused Adam that compiles a C++ extension the first time it runs.

### Running it

Each configuration is one command. Change the file name to change the experiment:

```bash
cd 05-zero-and-fsdp/src/deepspeed
uv run python -m torch.distributed.run --nproc_per_node 8 train.py --deepspeed_config configs/zero0.json
uv run python -m torch.distributed.run --nproc_per_node 8 train.py --deepspeed_config configs/zero1.json
uv run python -m torch.distributed.run --nproc_per_node 8 train.py --deepspeed_config configs/zero2.json
uv run python -m torch.distributed.run --nproc_per_node 8 train.py --deepspeed_config configs/zero3.json
uv run python compare.py
```

Set `--nproc_per_node` to the number of GPUs you have. `compare.py` prints the finished
runs as one table. DeepSpeed also ships its own launcher. It does the same thing on one
machine, and it is the launcher to use across several:

```bash
uv run deepspeed --num_gpus 8 train.py --deepspeed_config configs/zero2.json
```

`train.py` takes two more flags. `--steps` sets the length of the run, and `--save`
names a folder to write the trained weights to:

```bash
uv run deepspeed --num_gpus 8 train.py --deepspeed_config configs/zero2.json --steps 300 --save trained
uv run python generate.py trained
```

### What it measured

The table gives one row per config file for a 1.04B-parameter GPT on
8 GPUs of this machine. `zero0.json` is plain data parallelism, and the memory
saved is relative to it.

| config | peak GB per GPU | memory saved | ms per step | tokens per second |
|---|---|---|---|---|
| `zero0.json` | 23.3 | 0% | 176 | 46,431 |
| `zero1.json` | 6.3 | 73% | 88 | 93,113 |
| `zero2.json` | 5.9 | 75% | 95 | 85,845 |
| `zero2_overlap.json` | 6.9 | 71% | 89 | 91,194 |
| `zero3.json` | 5.2 | 78% | 247 | 33,049 |
| `zero3_defaults.json` | 6.2 | 73% | 218 | 37,348 |

Figure 11 draws the four stages, and three things stand out.

![Memory, throughput and loss for each stage](../assets/results/05-zero-and-fsdp/02_zero_with_deepspeed-1.png)

<sub><b>Figure 11.</b> A 1.04B-parameter GPT trained with DeepSpeed on 8 GPUs of this machine, with `zero0` as plain data parallelism. The left panel is the measured peak memory on the busiest GPU, with the formula for model state alone as a dashed line. The middle panel is throughput, and the right panel is the training loss. ZeRO-1 removes most of the memory, ZeRO-3 holds the least and is slower than ZeRO-2, and the loss curves coincide.</sub>

- **From plain data parallelism to ZeRO-1:** This is the large drop. The optimizer state
  was most of the memory.
- **From ZeRO-1 to ZeRO-2:** This saves a little more. The two send the same volume, and
  their step times stay within a few percent of each other.
- **ZeRO-3:** It holds the least and is 2.6x slower per step than ZeRO-2. That is
  the extra gathers, in milliseconds.

ZeRO-1 and ZeRO-2 are also faster than plain data parallelism here. Without ZeRO every
GPU runs the optimizer over the whole model. Sharded, each GPU updates only its own
slice. The loss curves track each other across all four runs, so the stages change the
cost of a step and not its result.

The last two rows of the table change one setting each, and both cost memory.

- **`zero2_overlap`:** It turns on `overlap_comm`. It holds extra buffers to do the
  overlap, so peak memory goes up. Compare its step time with `zero2` in the table to
  see whether the overlap bought anything on this network.
- **`zero3_defaults`:** It sets the stage to 3 and nothing else. The default
  `stage3_max_live_parameters` is one billion, and this model has about a billion
  parameters, so DeepSpeed may keep the whole model gathered. It uses more memory than
  ZeRO-2. `zero3.json` caps the setting at 1e8, which forces layers to be released.

### Train it, save it, use it

The notebook then trains to the end under ZeRO-2 and saves the weights. Over
300 steps the loss goes from 9.18 to
0.0016, as Figure 12 shows.

![Loss over the full run](../assets/results/05-zero-and-fsdp/02_zero_with_deepspeed-2.png)

<sub><b>Figure 12.</b> Training loss of the 1.04B-parameter GPT over 300 steps under ZeRO-2 on 8 GPUs. The loss falls from 9.18 to 0.0016, so the model learns its task under ZeRO as it would without it.</sub>

`generate.py` loads the saved weights on a single GPU with plain PyTorch and asks the
model to continue counting sequences. Before training it gets none of the twelve next
tokens right. After training it gets them, including a prompt that has to wrap around
the end of the vocabulary. A model trained under ZeRO is an ordinary model.

Saving differs under ZeRO-3, where no GPU holds the whole model. `train.py` calls
`engine.save_16bit_model`, which gathers the shards from every rank, and the config has
to set `stage3_gather_16bit_weights_on_model_save`.

## Notebook 3, FSDP

[`03_fsdp.ipynb`](03_fsdp.ipynb) does the same with PyTorch alone. FSDP is the PyTorch
implementation of ZeRO-3. On this machine it uses 77% less peak memory than
PyTorch's `DistributedDataParallel` (DDP), which is plain data parallelism, and it is
not slower.

FSDP does not shard the model as one long vector. It cuts it into **units**, usually one
transformer block each, and gathers, uses and frees each unit on its own, as
Figure 13 shows. Peak memory is then a GPU's own shard of everything plus the
largest single unit.

![FSDP shards the model one unit at a time](../assets/diagrams/fsdp-units.svg)

<sub><b>Figure 13.</b> FSDP groups the layers of a model into units, here two layers each. In the forward pass a unit is all-gathered, run and freed. In the backward pass it is all-gathered, differentiated, reduce-scattered and freed. Peak memory is a GPU's own shard plus the largest unit, never the whole model.</sub>

```python
for block in model.blocks:
    fully_shard(block)        # one unit per block
fully_shard(model)            # whatever is left: embeddings and head

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
```

FSDP has no engine. The optimizer is an ordinary `AdamW`. It is handed sharded
parameters, so its momentum and variance come out sharded too.

```bash
cd 05-zero-and-fsdp/src/fsdp
uv run python -m torch.distributed.run --nproc_per_node 8 shards.py
uv run python -m torch.distributed.run --nproc_per_node 8 train.py fsdp
```

### What a sharded parameter is

`shards.py` applies `fully_shard` to a model small enough to print. Every tensor is cut
along its first dimension and each rank keeps one piece. On 8 ranks, an
embedding table of shape `(8192, 64)` is stored on rank 0 as
`(1024, 64)`. The parameter still reports its full shape, and
`to_local()` returns the piece that lives on this GPU.

### Training with it

The table compares three runs of the same 1B-parameter GPT on 8 GPUs: DDP,
FSDP, and FSDP with gathered weights kept after the forward pass.

| mode | weights stored per GPU | peak GB per GPU | ms per step |
|---|---|---|---|
| DDP | 1041M | 23.3 | 151 |
| FSDP | 130M | 5.4 | 109 |
| FSDP, keep after forward | 130M | 8.9 | 90 |

FSDP stores 1/8 of the weights on each GPU and uses 77% less peak memory
than DDP, with the same loss curve, as Figure 14 shows.

![Memory, step time and loss under DDP and FSDP](../assets/results/05-zero-and-fsdp/03_fsdp-1.png)

<sub><b>Figure 14.</b> The same 1B-parameter GPT trained on 8 GPUs of this machine under DDP, FSDP and FSDP with `reshard_after_forward=False`. The panels are peak memory on the busiest GPU, time per step and training loss. FSDP uses 77% less peak memory than DDP, keeping the gathered weights gives part of that back, and the loss curves coincide.</sub>

The third row sets `reshard_after_forward=False`, which keeps the gathered weights of
each unit until the backward pass has used them. It costs memory and saves one gather
per unit. That is the trade from the section on hiding communication, as a single flag.

FSDP is not slower than DDP on this machine, even though it communicates more. The GPUs
here are joined by NVLink, where gathering one block is quick next to the math. On a
slower network the order can reverse.

## Choosing a stage

The choice follows from what fits on one GPU. The table gives the choice for four
situations, and Figure 15 draws it as two questions.

| Situation | Use |
|---|---|
| Model state and activations fit comfortably | Plain data parallelism |
| Weights fit, optimizer state does not | ZeRO-2 |
| You want memory back for a larger batch | ZeRO-2 |
| The weights do not fit on one GPU | ZeRO-3 or FSDP |

![Which ZeRO stage](../assets/sketches/sketch-choose-zero.svg)

<sub><b>Figure 15.</b> Two questions choose the stage. If the weights, the gradients and the optimizer state all fit on one GPU with room for activations, use plain data parallelism. If only the weights fit with room for activations, use ZeRO-2. Otherwise use ZeRO-3 or FSDP.</sub>

Memory freed by ZeRO can be spent on a larger batch per GPU, which can shorten training.
A larger batch also means more compute per step, and ZeRO-3 adds communication on top.
Whether the trade is worth it depends on the model, the batch and the network, so
measure it.

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> A 4B-parameter model uses 2 bytes per parameter for weights, 2 for gradients and 6 for optimizer state, on 8 GPUs. How much model state does each GPU hold with no ZeRO, and with each of the three stages?</summary>

No ZeRO: 4 x (2 + 2 + 6) = 40 GB. ZeRO-1: 4 x (2 + 2 + 6/8) = 19 GB. ZeRO-2: 4 x (2 + (2 + 6)/8) = 12 GB. ZeRO-3: 4 x (2 + 2 + 6)/8 = 5 GB.

</details>

<details>
<summary><b>2.</b> ZeRO-2 saves more memory than ZeRO-1 with the same communication. What does it do differently?</summary>

It frees each gradient as soon as the gradient is reduce-scattered and keeps only the slice it owns. ZeRO-1 holds the full gradient until the backward pass is over.

</details>

<details>
<summary><b>3.</b> ZeRO-3 is the only stage that changes the forward pass. Why?</summary>

It is the only stage that shards the weights. A layer cannot run on a shard, so its full weights are all-gathered before it runs and freed afterwards.

</details>

<details>
<summary><b>4.</b> An 80 GB GPU has 40 GB of model state without ZeRO and 5 GB with ZeRO-3. Each input needs 0.8 GB of activations. What is the largest batch in each case?</summary>

Without ZeRO, 40 GB is left for activations: 50 inputs. With ZeRO-3, 75 GB is left: 93 inputs.

</details>

<details>
<summary><b>5.</b> In that example a step takes 19 ms without ZeRO and 73 ms with ZeRO-3. Does the larger batch make ZeRO-3 better for throughput?</summary>

No. 50 inputs in 19 ms is about 2.6 inputs per ms. 93 inputs in 73 ms is about 1.3. The extra communication costs more than the larger batch gains. Use ZeRO-3 when the model does not fit. It does not buy speed.

</details>

<details>
<summary><b>6.</b> With FSDP, what decides peak memory, and what would happen if the whole model were one unit?</summary>

A GPU's own shard plus the largest unit it has to gather. With the whole model as one unit, the whole model is gathered at once and nothing is saved.

</details>

<details>
<summary><b>7.</b> Find the flaw: "ZeRO-3 shards more than ZeRO-2, so setting `stage` to 3 in DeepSpeed always uses less memory."</summary>

The setting `stage3_max_live_parameters` decides how many gathered parameters may stay resident, and its default is a billion. For a model of about that size DeepSpeed may keep the whole model gathered, and ZeRO-3 then uses more memory than ZeRO-2. Lower the setting to force layers to be released.

</details>

## What to remember

- ZeRO is data parallelism with the redundant copies of the model state removed. Every
  GPU still computes the whole model, and all stages end with the same weights.
- ZeRO-1 shards the optimizer state and ZeRO-2 also frees the gradients a GPU does not
  own. Both replace the all-reduce with a reduce-scatter and an all-gather, for the same
  bytes on the network.
- ZeRO-3 also shards the weights. Each layer is gathered, used and freed, forward and
  backward. Memory falls as `1/N` and communication rises by half.
- On this machine the 1.04B-parameter GPT peaks at
  23.3 GB per GPU without ZeRO and 5.2 GB with
  ZeRO-3, and the ZeRO-3 step is 2.6x slower than the ZeRO-2 step.
- FSDP is ZeRO-3 in PyTorch, applied one unit at a time. Here it uses 77% less
  peak memory than DDP.

These results imply an order of preference. ZeRO-2 is the default whenever the weights
fit, because it saves memory for no extra communication. ZeRO-3 and FSDP are for models
whose weights do not fit on one GPU, and their cost depends on the network: NVLink hides
most of it here, and a slower network may not.

ZeRO has two limits. It does not shard
activations, so it cannot help when one batch of activations is too large. Every GPU
also still runs every layer in full, so ZeRO does not divide the computation. Dividing the
work inside a layer needs a technique that splits the model itself.
