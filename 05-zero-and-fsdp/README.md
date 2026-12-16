# ZeRO and FSDP

![In plain words: Eight students each carry the whole textbook. ZeRO tears it into eight parts, one each, and they pass a chapter around only when somebody needs to read it.](../assets/callouts/05-zero-and-fsdp-plain-words.svg)

Data parallelism puts a complete copy of everything on every GPU. With eight GPUs that
is eight identical sets of weights and eight identical optimizers. Seven of them are
redundant.

![ZeRO removes the copies one state at a time](../assets/diagrams/zero-memory.svg)

ZeRO, the Zero Redundancy Optimizer, removes those copies. This module builds it by
hand, then uses the two libraries that ship it: DeepSpeed, and PyTorch's own FSDP.

## Skill map

What this module teaches, one line per skill. Rate yourself on each before you
start and again at the end: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Explain the redundancy in data parallelism that ZeRO removes |
| 2 | Say what each ZeRO stage shards and what it leaves replicated |
| 3 | Write the three stages with reduce-scatter and all-gather |
| 4 | Work out bytes per GPU and network passes per step for any stage |
| 5 | Run each stage with DeepSpeed from a config file and read its settings |
| 6 | Apply FSDP to a model and choose its units |
| 7 | Choose a stage for a given model and cluster |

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

ZeRO goes after the model state and leaves activations alone, and there is a reason. The
model state is identical on every GPU, so all but one copy is waste. Activations are
not copies. Each GPU ran a different slice of the data, so its activations are its own
and no other GPU has them to share.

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

![Sharding cuts every tensor into one piece per GPU](../assets/diagrams/zero-partition.svg)

One thing does not change. Every GPU still runs the forward and backward pass over the
entire model on its own slice of data. ZeRO does not divide the computation. It only
changes where the state lives between computations. That makes it a memory optimization
layered on data parallelism, not a new kind of parallelism.

## Two collectives

Sharding needs two operations, and together they are an operation data parallelism
already uses.

![all-reduce = reduce-scatter + all-gather](../assets/diagrams/allreduce-identity.svg)

- **Reduce-scatter** sums a tensor across all GPUs, like an all-reduce, but each GPU
  receives only its own slice of the sum.
- **All-gather** is the reverse. Each GPU contributes its slice and every GPU ends with
  the whole tensor.

An all-reduce is exactly a reduce-scatter followed by an all-gather. ZeRO uses the two
halves separately and puts work between them.

## ZeRO-1, shard the optimizer state

The optimizer state is the largest of the three, so it goes first. Weights and
gradients stay replicated.

![ZeRO-1 shards the optimizer state](../assets/diagrams/zero-1.svg)

1. **Forward and backward** run as usual. Every GPU has the full weights and computes
   the full gradient.
2. **Reduce-scatter:** The gradients are summed across GPUs, and each GPU receives only
   the slice that matches the optimizer state it owns.
3. **Optimizer step:** Each GPU updates its own slice of the weights.
4. **All-gather:** Each GPU now holds one fresh slice and stale values everywhere else.
   The fresh slices are shared, and every GPU has the full updated weights again.

The communication is the same as plain data parallelism. An all-reduce was already a
reduce-scatter and an all-gather. ZeRO-1 runs the same two halves and puts the optimizer
step in the middle.

## ZeRO-2, shard the gradients too

In ZeRO-1 every GPU still holds the full gradient. But once a gradient has been
reduce-scattered, a GPU has no use for the parts it does not own.

![ZeRO-2 drops the gradients it does not own](../assets/diagrams/zero-2.svg)

ZeRO-2 discards them immediately. Nothing else changes: the same reduce-scatter, the
same optimizer step, the same all-gather. The saving comes from freeing memory earlier,
not from any new communication.

Because it costs nothing extra and saves more, ZeRO-2 is the better default of the two.

## ZeRO-3, shard the weights

The last copy is the weights themselves. ZeRO-3 shards those, so at rest no GPU holds
the model.

![ZeRO-3 borrows each layer then gives it back](../assets/diagrams/zero-3.svg)

That changes the forward pass, which until now needed no special handling. Before a
layer can run, its full weights have to be rebuilt.

![ZeRO-3, one layer at a time](../assets/diagrams/zero-3.gif)

- **Forward:** For each layer: all-gather its weights, compute, then free the gathered
  copy and keep only the local shard.
- **Backward:** The same again in reverse, because differentiating a layer needs its
  full weights too. After the gradient is computed it is reduce-scattered, exactly as in
  ZeRO-2.
- **Optimizer step:** Each GPU updates its shard. There is no all-gather afterwards,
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

![ZeRO-3 pays for its memory in network time](../assets/diagrams/zero-overlap.svg)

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

[`01_zero_from_scratch.ipynb`](01_zero_from_scratch.ipynb) builds every stage by hand.
The scripts are in `src/zero/`, and each stage is one short file you can run directly:

```bash
cd 05-zero-and-fsdp/src/zero
uv run python -m torch.distributed.run --nproc_per_node 2 primitives.py
uv run python -m torch.distributed.run --nproc_per_node 2 zero1.py
```

### The collectives, on eight numbers

It starts with `primitives.py`, which runs the collectives on vectors small enough to
check in your head. Rank 0 holds `[1, 2, 3, 4]` and rank 1 holds `[10, 20, 30, 40]`.

| After | Rank 0 holds | Rank 1 holds |
|---|---|---|
| all-reduce | `[11, 22, 33, 44]` | `[11, 22, 33, 44]` |
| reduce-scatter | `[11, 22]` | `[33, 44]` |
| all-gather of those | `[11, 22, 33, 44]` | `[11, 22, 33, 44]` |

The last two rows together are the first one. That is the identity ZeRO is built on.

### Four training loops

Then a transformer with exactly 260 parameters, trained four ways. The baseline loop is
the starting point:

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
two GPUs. These are the values it printed.

The two ranks see different data, so they compute different gradients:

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
the top two rows, rank 1 the bottom two. No rank ever holds the whole average:

```text
rank 0: [-0.0044, -0.0071, 0.0129, -0.0014, 0.004, 0.0063, -0.008, -0.0023]
rank 1: [-0.003, 0.0005, -0.0081, 0.0106, -0.0039, -0.007, 0.0058, 0.0051]
```

Each rank runs Adam on its own eight weights. For rank 0's first weight the gradient is
-0.0044, and the weight moves from -0.3241 to
-0.3141. On the first step Adam moves every weight by almost exactly the
learning rate, 0.01, against the sign of its gradient.

The all-gather then hands both updated halves to both ranks, and the matrix is whole and
identical everywhere again. [`WALKTHROUGH.md`](WALKTHROUGH.md) works through all three
stages this way.

### What each stage held

Measured on two ranks, counting 2 bytes per weight and gradient and 4 bytes per
optimizer tensor:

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
shipped in.

### Three calls change

`deepspeed.initialize` wraps the model and returns an engine, and the loop talks to the
engine:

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

| Key | Default | What it does |
|---|---|---|
| `stage` | 0 | 0 is plain data parallelism. 1 shards optimizer state, 2 adds gradients, 3 adds weights. |
| `overlap_comm` | false | Overlap the reduction of gradients with the backward pass. It keeps extra buffers, so it costs memory. |
| `contiguous_gradients` | true | Copy gradients into one contiguous buffer as they are produced, to avoid fragmentation. |
| `reduce_bucket_size` | 5e8 | Elements reduced in one collective. Smaller buckets use less memory and send more often. |
| `allgather_bucket_size` | 5e8 | The same limit for the all-gather after the optimizer step. |
| `stage3_max_live_parameters` | 1e9 | Stage 3 only. How many gathered parameters may stay resident before they are released. |
| `stage3_prefetch_bucket_size` | 5e7 | Stage 3 only. The buffer used to fetch upcoming layers ahead of time. |
| `stage3_param_persistence_threshold` | 1e5 | Stage 3 only. Tensors smaller than this are not sharded. |

`"torch_adam": true` tells DeepSpeed to use PyTorch's own Adam. Its default is a fused
Adam that compiles a C++ extension the first time it runs.

### Running it

One command per configuration. Change the file name to change the experiment:

```bash
cd 05-zero-and-fsdp/src/deepspeed
uv run python -m torch.distributed.run --nproc_per_node 8 train.py --deepspeed_config configs/zero0.json
uv run python -m torch.distributed.run --nproc_per_node 8 train.py --deepspeed_config configs/zero1.json
uv run python -m torch.distributed.run --nproc_per_node 8 train.py --deepspeed_config configs/zero2.json
uv run python -m torch.distributed.run --nproc_per_node 8 train.py --deepspeed_config configs/zero3.json
uv run python compare.py
```

Set `--nproc_per_node` to the number of GPUs you have. `compare.py` prints the finished
runs as one table.

DeepSpeed ships its own launcher, which does the same thing on one machine and is what
you would use across several:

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

A 1.04B-parameter GPT on 8 GPUs:

| config | peak GB per GPU | memory saved | ms per step | tokens per second |
|---|---|---|---|---|
| `zero0.json` | 23.3 | 0% | 173 | 47,111 |
| `zero1.json` | 6.3 | 73% | 88 | 92,631 |
| `zero2.json` | 5.9 | 75% | 93 | 87,850 |
| `zero2_overlap.json` | 6.9 | 71% | 89 | 91,955 |
| `zero3.json` | 5.2 | 78% | 232 | 35,208 |
| `zero3_defaults.json` | 6.2 | 73% | 216 | 37,768 |

![Memory, step time and loss for each stage](../assets/results/05-zero-and-fsdp/02_zero_with_deepspeed-1.png)

- **Stage 0 to stage 1** is the big drop. The optimizer state was most of the memory.
- **Stage 1 to stage 2** saves a little more. The two send the same volume, and their
  step times stay within a few percent of each other.
- **Stage 3** holds the least and is 2.5x slower per step than stage 2. That is
  the extra gathers, in milliseconds.

Stages 1 and 2 are also faster than stage 0 here. In stage 0 every GPU runs the
optimizer over the whole model. Sharded, each one updates only its own slice.

The loss curves track each other across all of them.

The last two rows change one setting each.

- **`zero2_overlap`** turns on `overlap_comm`. It holds extra buffers to do the
  overlap, so peak memory goes up. Compare its step time with `zero2` to see whether it
  bought anything on this interconnect.
- **`zero3_defaults`** sets the stage to 3 and nothing else. The default
  `stage3_max_live_parameters` is one billion, and this model has about a billion
  parameters, so DeepSpeed is allowed to keep the whole model gathered. It uses more
  memory than stage 2. `zero3.json` caps it at 1e8, which forces layers to be released.

### Train it, save it, use it

The notebook then trains to the end under stage 2 and saves the weights. Over
300 steps the loss goes from 9.18 to
0.0016.

![Loss over the full run](../assets/results/05-zero-and-fsdp/02_zero_with_deepspeed-2.png)

`generate.py` loads the saved weights on a single GPU with plain PyTorch and asks the
model to continue counting sequences. Before training it gets none of the twelve next
tokens right. After, it gets them, including a prompt that has to wrap around the end of
the vocabulary. A model trained under ZeRO is an ordinary model.

Saving differs under stage 3, where no GPU holds the whole model. `train.py` calls
`engine.save_16bit_model`, which gathers the shards from every rank, and the config has
to set `stage3_gather_16bit_weights_on_model_save`.

## Notebook 3, FSDP

[`03_fsdp.ipynb`](03_fsdp.ipynb) does the same with PyTorch alone. Fully Sharded Data
Parallel is PyTorch's implementation of ZeRO-3.

![FSDP shards the model one unit at a time](../assets/diagrams/fsdp-units.svg)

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

The same 1B GPT on 8 GPUs:

| mode | weights stored per GPU | peak GB per GPU | ms per step |
|---|---|---|---|
| DDP | 1041M | 23.3 | 150 |
| FSDP | 130M | 5.4 | 114 |
| FSDP, keep after forward | 130M | 8.9 | 90 |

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

![Which ZeRO stage](../assets/sketches/sketch-choose-zero.svg)

Memory freed by ZeRO can be spent on a larger batch per GPU, which can shorten training.
But a larger batch also means more compute per step, and ZeRO-3 adds communication on
top. Whether the trade is worth it depends on the model, the batch and the wire, so it
is something to measure.

## Test yourself

Answer each one out loud or on paper before you open it. A question you cannot
answer points at the section to read again.

<details>
<summary><b>1.</b> A 4B-parameter model uses 2 bytes per parameter for weights, 2 for gradients and 6 for optimizer state, on 8 GPUs. How much model state does each GPU hold with no ZeRO, and with each of the three stages?</summary>

No ZeRO: 4 x (2 + 2 + 6) = 40 GB. ZeRO-1: 4 x (2 + 2 + 6/8) = 19 GB. ZeRO-2: 4 x (2 + (2 + 6)/8) = 12 GB. ZeRO-3: 4 x (2 + 2 + 6)/8 = 5 GB.

</details>

<details>
<summary><b>2.</b> ZeRO-2 saves more memory than ZeRO-1 with exactly the same communication. What is it doing differently?</summary>

It frees each gradient as soon as it has been reduce-scattered, keeping only the slice it owns. ZeRO-1 held the full gradient until the backward pass was over.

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

No. 50 inputs in 19 ms is about 2.6 inputs per ms. 93 inputs in 73 ms is about 1.3. The extra communication costs more than the larger batch gains. ZeRO-3 is for when the model does not fit, not for speed.

</details>

<details>
<summary><b>6.</b> With FSDP, what decides peak memory, and what would happen if the whole model were one unit?</summary>

A GPU's own shard plus the largest unit it has to gather. With the whole model as one unit, the whole model is gathered at once and nothing is saved.

</details>

<details>
<summary><b>7.</b> DeepSpeed stage 3 on a small model used more memory than stage 2. What setting is the likely cause?</summary>

`stage3_max_live_parameters`. Its default allows a billion gathered parameters to stay resident, which can be the entire model.

</details>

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
