# Tensor parallelism

![In plain words: Cut every big table of numbers in the model into strips, one strip per GPU. Each GPU does its share of every multiplication and they add the shares together.](../assets/callouts/06-tensor-parallelism-plain-words.svg)

Sharding a model's state across GPUs gets the weights to fit. It leaves one limit in
place: a layer still has to exist in full, on one GPU, while it runs, and so do the
activations it produces.

![Only tensor parallelism splits the activations](../assets/diagrams/tp-split.svg)

Tensor parallelism removes that limit. It cuts each weight matrix into pieces, gives
every GPU one piece of every layer for good, and has the GPUs compute each layer
together. This module builds it from a single matrix product up to a transformer, trains
with it, and then uses it for the job it is best at, which is serving a model too large
for one GPU.

## Skill map

What this module teaches, one line per skill. Rate yourself on each before you
start and again at the end: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Split a matrix product by columns and by rows and name the collective each needs |
| 2 | Explain why columns then rows gives two layers for one all-reduce |
| 3 | Apply the split to attention and to the feed-forward network |
| 4 | Count the all-reduces in a model and say why they cannot be overlapped |
| 5 | Compare what data parallelism, ZeRO-3 and tensor parallelism each divide |
| 6 | Size the memory for training and for serving under tensor parallelism |
| 7 | Split a fixed set of GPUs between tensor-parallel degree and replicas |

## Where it fits

There are three ways to spread a model across GPUs, and they cut along different lines.

| | What each GPU holds | What is divided |
|---|---|---|
| Data parallelism | the whole model, part of the batch | the data |
| Splitting by layer | some of the layers, all of each one | the depth of the model |
| Tensor parallelism | a slice of every layer | the width of every layer |

Splitting by layer does nothing when one layer is too large on its own. In a model with
hundreds of billions of parameters, a single projection matrix can be bigger than a
GPU. Tensor parallelism is sometimes called intra-layer model parallelism for this
reason: it is the one that works inside a layer.

One cut pays four times. A GPU that holds a slice of a weight matrix computes gradients
only for that slice, and its optimizer keeps notes only for that slice. So weights,
gradients and optimizer state all shrink together. And because each GPU produces only
its share of a split layer's output, the activations inside those layers shrink too.

Sharding the stored state, as ZeRO-3 does, also leaves each GPU with a fraction of the
weights. The difference is in how a layer gets used. ZeRO-3 rebuilds the whole layer on
every GPU before running it, which moves a lot of data but can be started early and
allowed to take its time. Tensor parallelism never rebuilds a layer. It moves less
data, far more often, and nothing can go on until each exchange has finished.

That is why the wiring matters here more than anywhere else. Inside one server the GPUs
are usually joined directly by NVLink. Between servers the path is a network such as
InfiniBand or Ethernet, which is slower. Tensor parallelism belongs on the fast links.

## Tensor parallelism for one matrix product

A linear layer computes `Y = X W`. Matrix multiplication is where nearly all the work in
a neural network goes, so if this one product can be split, almost everything can.

The example throughout is a 4 by 2 input and a 2 by 2 weight:

```text
X = [0, 1]        W = [10, 30]        Y = X W = [ 20,  40]
    [2, 3]            [20, 40]                  [ 80, 180]
    [4, 5]                                      [140, 320]
    [6, 7]                                      [200, 460]
```

There are two ways to hand half of `W` to each of two GPUs.

### Split by columns

Cut `W` into its columns and give one to each GPU. A column of `W` produces a column of
`Y`, and to compute it a GPU needs every column of `X`.

![Split the weights by columns and the outputs sit side by side](../assets/diagrams/tp-column.svg)

So the input is **broadcast**: every GPU gets all of it. Each GPU multiplies, and the
results are placed side by side with an **all-gather**. If only one GPU needs the
answer, a plain gather to that GPU is enough.

### Split by rows

Cut `W` into its rows instead. A row of `W` only ever multiplies the matching column of
`X`, so each GPU needs just that column.

![Split the weights by rows and the outputs have to be added](../assets/diagrams/tp-row.svg)

So the input is **scattered**: every GPU gets one slice. Each GPU's product is the full
size of `Y`, but it is only part of the true value. The parts are added with an
**all-reduce**, or a plain reduce if one GPU needs the answer.

| | Column split | Row split |
|---|---|---|
| Each GPU's input | all of `X` | a slice of `X` |
| Each GPU's output | a slice of `Y` | a partial sum of all of `Y` |
| To hand out the input | broadcast | scatter |
| To assemble the output | all-gather or gather | all-reduce or reduce |

## Two layers, one all-reduce

A real network stacks layers. Take a feed-forward network, `Y2 = f(X W1) W2`, where `f`
is an activation applied element by element.

Split both layers by columns and there is a collective after each: the first layer's
output has to be all-gathered before the second layer can begin.

That is unnecessary. A column split leaves its output sliced across the GPUs, and a row
split wants its input sliced across the GPUs. Put them in that order and they fit.

![Columns first, rows second, and one all-reduce for two layers](../assets/diagrams/tp-mlp.svg)

The first layer's output never leaves the GPU that computed it. The activation function
is applied in place, on each slice. The only communication is one all-reduce after the
second layer.

The order matters. Cut the first layer by rows and the second by columns, and the full
output of the first layer has to be summed across GPUs before the second can use it.

![The order of the two cuts decides how often the GPUs talk](../assets/diagrams/tp-order.svg)

## Tensor parallelism in a transformer

### Attention

Attention projects its input into queries, keys and values, cuts the result into heads,
runs attention inside each head, joins the heads back together, and applies an output
projection.

The heads are independent. A head only ever uses its own queries, keys and values. So
split the three projections by columns along head boundaries, and each GPU owns whole
heads. It can run attention for them, softmax included, with no help from anyone.

![Attention heads are already independent](../assets/diagrams/tp-attention.svg)

The output projection takes the joined heads back to the model's width. Each GPU has
only its own heads, so that projection is split by rows, and one all-reduce at the end
of the attention block sums the pieces.

### The whole block

The feed-forward network is the two-layer case. Together that makes two all-reduces per
transformer block.

![Two all-reduces per transformer block](../assets/diagrams/tp-block.svg)

The layer norms and the residual additions stay whole on every GPU. They are small, and
they work on the full hidden vector, which is exactly what each all-reduce has just
produced.

### Sequence parallelism

![Sequence parallelism splits the tokens between split layers](../assets/diagrams/tp-sequence.svg)

Between split regions every GPU still holds the full hidden vector for every token,
because layer norm and the residual addition work across the whole width. Sequence
parallelism removes that copy. The row-split layer ends with a reduce-scatter along the
token dimension, so each GPU receives the summed output for 1/N of the tokens. Layer
norm works one token at a time and runs on that share. An all-gather brings the tokens
back together just before the next column-split layer. A reduce-scatter and an
all-gather move the same volume as the all-reduce they replace.

## What it costs

Tensor parallelism reduces memory by communicating more often, and in larger amounts,
than anything before it.

- **How often:** Data parallelism synchronizes once per step. Tensor parallelism
  synchronizes after every split region of every layer.
- **How much:** Each all-reduce carries an activation, whose size is the batch size
  times the sequence length times the hidden size.
- **When:** This is the one that hurts.

![A tensor-parallel all-reduce cannot hide](../assets/diagrams/tp-critical-path.svg)

A gradient in data parallelism can travel while the backward pass carries on, because
nothing is waiting for it. Here the very next operation needs the summed output. Until
the all-reduce returns the GPU has nothing useful to do. The communication is on the
critical path.

So tensor parallelism is used at a modest degree, usually the eight or so GPUs inside
one machine, joined by the fastest link available. It is not stretched across a
datacenter network.

It is still worth having, for two reasons. It is the only one of the three that helps
when a single layer is too big. And because it slices the activations as well as the
weights, it frees memory that can go to a larger batch.

## Notebook 1, tensor parallelism from scratch

[`01_tensor_parallelism_from_scratch.ipynb`](01_tensor_parallelism_from_scratch.ipynb)
builds all of the above. The scripts are in `src/tp/`.

```bash
cd 06-tensor-parallelism/src/tp
uv run python -m torch.distributed.run --nproc_per_node 2 matmul.py
uv run python -m torch.distributed.run --nproc_per_node 2 tiny_block.py
uv run python -m torch.distributed.run --nproc_per_node 8 train.py
uv run python -m torch.distributed.run --nproc_per_node 2 inspect_splits.py
uv run python -m torch.distributed.run --nproc_per_node 8 measure_allreduce.py
```

### The matrix product, on two GPUs

`matmul.py` runs the 4 by 2 example with real collectives. Under the row split, the two
ranks compute

```text
rank 0: [[0, 0], [20, 60], [40, 120], [60, 180]]
rank 1: [[20, 40], [60, 120], [100, 200], [140, 280]]
```

and the all-reduce adds them into `[[20, 40], [80, 180], [140, 320], [200, 460]]`, the
product computed on one GPU. The script asserts that all three splits match.

### The two layers

`layers.py` turns the splits into replacements for `nn.Linear`. Each keeps one slice of
an ordinary layer's weight:

```python
class ColumnParallelLinear(nn.Module):
    def forward(self, x):
        return F.linear(CopyToParallel.apply(x), self.weight, self.bias)


class RowParallelLinear(nn.Module):
    def forward(self, x):
        out = ReduceFromParallel.apply(F.linear(x, self.weight))
        return out if self.bias is None else out + self.bias      # the bias is added once, after the sum
```

The two helper functions carry the communication, and each does its work in one
direction only.

| Function | Forward | Backward |
|---|---|---|
| `CopyToParallel`, before a column split | nothing | all-reduce the gradient |
| `ReduceFromParallel`, after a row split | all-reduce the output | nothing |

The backward all-reduce is easy to miss. The same input feeds a different slice of the
weights on every GPU, and each slice returns only its own piece of that input's
gradient. The true gradient is the sum.

### A block you can count

`tiny_block.py` splits a block with a hidden size of 4, two heads and a feed-forward
width of 16 across two GPUs. The whole block has 228 parameters. Each GPU ends up with
124: the matrices halve exactly, and the two layer norms and one bias stay whole. The
output matches the unsplit block to floating-point rounding.
[`WALKTHROUGH.md`](WALKTHROUGH.md) does the same block by hand.

### Training a 1B model

`train.py` builds a GPT, swaps every block for its split version, and trains it. Every
rank gets the same batch, and nothing synchronizes gradients at the end of the step.

| degree | share of the weights | peak GB per GPU | forward ms | backward ms | update ms | ms per step | time inside all-reduce | final loss |
|---|---|---|---|---|---|---|---|---|
| TP=1 | 100% | 19.4 | 19 | 34 | 50 | 103 | 0% | 4.456 |
| TP=2 | 52% | 10.0 | 18 | 31 | 26 | 76 | 20% | 4.456 |
| TP=4 | 27% | 5.3 | 23 | 35 | 15 | 72 | 27% | 4.456 |
| TP=8 | 15% | 3.0 | 23 | 45 | 9 | 76 | 31% | 4.456 |

![Memory, step time, network share and loss at each degree](../assets/results/06-tensor-parallelism/01_tensor_parallelism_from_scratch-1.png)

- **The loss is identical at every degree:** Splitting a layer across GPUs does not
  change what the layer computes.
- **Memory falls, but not as 1/N:** The embeddings, the head, the layer norms and the
  residual stream are whole on every GPU.
- **Step time improves by far less than the degree:** The optimizer update shrinks,
  because each rank updates only its own weights. The forward and backward passes do
  not: the smaller matmuls are paid for in all-reduces, which by TP=8 are
  31% of the step. The shortest step was at
  TP=4, 1.4x shorter than one GPU.
  At TP=8 it is 1.4x shorter, not 8x.

### Which weights are split

`inspect_splits.py` lists every tensor of one block with its shape in the whole block
and on one GPU. The six matrices are cut. The four layer-norm vectors and the down
projection's bias are kept whole, and inside a block they are a rounding error. What
keeps a GPU's share of the model above 1/N is outside the blocks: the embeddings and the
output head.

### What one all-reduce costs

`measure_allreduce.py` times a single all-reduce at several payload sizes.

| payload | TP=2, microseconds | TP=8, microseconds |
|---|---|---|
| 1 thousand elements | 68 | 137 |
| 64 thousand elements | 60 | 120 |
| this model, 4 x 255 tokens x 2048 | 111 | 365 |
| a larger model, 8 x 2048 tokens x 4096 | 875 | 1,346 |

A small all-reduce is not free: there is a fixed price for starting a collective. Then
it sets the all-reduce against the piece of math it follows.

| degree | up projection on one rank, microseconds | all-reduce of the block output, microseconds | all-reduce against the matmul |
|---|---|---|---|
| TP=2 | 152 | 109 | 0.7x |
| TP=8 | 59 | 159 | 2.7x |

The matmul gets cheaper as the degree rises, because each rank multiplies by a narrower
slice. The all-reduce carries the same full-width output across more ranks. That ratio
is why efficiency falls with the degree.

### The same thing with PyTorch

PyTorch ships this as
[`torch.distributed.tensor.parallel`](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html).
The split is described as a plan:

```python
model = parallelize_module(model, mesh, {"up": ColwiseParallel(), "down": RowwiseParallel()})
```

## Notebook 2, tensor parallelism for inference

[`02_tensor_parallelism_for_inference.ipynb`](02_tensor_parallelism_for_inference.ipynb)
uses it where it matters most.

```bash
cd 06-tensor-parallelism/src/inference
uv run python -m torch.distributed.run --nproc_per_node 4 serve.py 4
uv run python -m torch.distributed.run --nproc_per_node 8 serve.py 4
```

The second command launches 8 ranks with a degree of 4, which makes two replicas.

### Why inference is different

Serving has no gradients and no optimizer, so state sharding has only the weights to
work with, and gathering a layer for every token is far too slow. A copy of the model on
every GPU does not help when one copy does not fit.

Tensor parallelism splits the model across a group for good. It also does something
nothing else here does: it makes a single request finish sooner, because every GPU in
the group is working on that same request.

A server holds two things, the weights and the KV cache, which is the keys and values
each layer keeps so that later tokens can reuse them. Tensor parallelism divides both.
The cache is divided because each GPU only caches the heads it owns.

### The model

The notebook builds a model with the shape of Qwen2.5-72B: 80 layers, a hidden size of
8192, 64 attention heads sharing 8 key and value heads. Its weights are random, since
memory and timing depend on the shapes and not on the values, and it is built one slice
at a time so there is nothing to download and no rank ever holds the whole thing. In
bf16 it is 133 GB. The cards here have 79 GB.

### Across 2, 4 and 8 GPUs

On one GPU it does not load. Split across a group:

| degree | weights per GPU | free per GPU | first token | serving load |
|---|---|---|---|---|
| TP=2 | 68 GB | 11 GB | 371 ms | loads, cannot serve |
| TP=4 | 35 GB | 44 GB | 228 ms | serves |
| TP=8 | 19 GB | 61 GB | 164 ms | serves |

![Where the card goes, and how long one request waits](../assets/results/06-tensor-parallelism/02_tensor_parallelism_for_inference-1.png)

- **Loading is not serving:** At the smallest degree that fits, the weights fill the
  card. There is no room left for the KV cache of a real batch.
- **Latency falls as the degree rises:** Each GPU multiplies smaller matrices for the
  same request.
- **It does not fall in proportion:** The two all-reduces per layer are still there,
  across more ranks.

### Eight GPUs, three ways

![Tensor parallel inside a group, replicas across groups](../assets/diagrams/tp-layout.svg)

The same GPUs can be one large group or several small ones, each holding a full copy of
the model and serving different requests.

| plan | first token | tokens per second | serving load |
|---|---|---|---|
| 1 x TP=8 | 164 ms | 7,811 | serves |
| 2 x TP=4 | 230 ms | 10,297 | serves |
| 4 x TP=2 | 376 ms | 12,007 | loads, cannot serve |

![Latency and throughput for each plan](../assets/results/06-tensor-parallelism/02_tensor_parallelism_for_inference-2.png)

The two columns move in opposite directions. A large group answers each request fastest
and works on one batch at a time. Small groups are slower per request and there are more
of them, so the total goes up.

There is a floor, and the last column shows it. A group has to hold the model with room
left for its cache. A plan that cannot hold a serving load is not an option, whatever
its tokens per second.

In practice the degree is chosen first, from the latency that has been promised and the
memory a request needs. Replicas are added after that, until the traffic is covered.

## How it combines

Tensor parallelism is rarely used alone. The usual arrangement puts it inside a machine,
where the link is fast, and puts something that communicates less often between
machines.

| | Data parallelism | ZeRO-3 | Tensor parallelism |
|---|---|---|---|
| Divides | the batch | where state is stored | every layer |
| Weights per GPU | all | 1/N | about 1/N |
| Activations per GPU | all of its batch | all of its batch | about 1/N |
| Communicates | once per step | twice per layer | twice per layer |
| Can overlap with compute | yes | partly | no |
| Good across machines | yes | yes | no |

## Test yourself

Answer each one out loud or on paper before you open it. A question you cannot
answer points at the section to read again.

<details>
<summary><b>1.</b> A two-layer network computes `Z = (X W1) W2` on two GPUs. Method A splits `W1` by columns and `W2` by rows. Method B splits `W1` by rows and `W2` by columns. Which collectives does each need for the input and the output?</summary>

Method A: broadcast `X`, and reduce or all-reduce the partial outputs. Method B: scatter `X`, and gather or all-gather the output columns.

</details>

<details>
<summary><b>2.</b> In those two methods, how much data has to be exchanged between the layers?</summary>

Method A: none. Each GPU's slice of the first layer's output is exactly what its slice of the second layer needs. Method B: the first layer leaves partial sums, and the second needs the whole result on both GPUs, so the intermediate activation has to be all-reduced.

</details>

<details>
<summary><b>3.</b> ZeRO-3 and tensor parallelism both leave each GPU holding 1/N of the weights. What does tensor parallelism divide that ZeRO-3 cannot?</summary>

The activations. Under ZeRO-3 every GPU still runs each layer in full. Under tensor parallelism each GPU computes only its slice of a layer, so the activations inside the layer are sliced too.

</details>

<details>
<summary><b>4.</b> A model has 32 layers. How many all-reduces does one forward pass make under tensor parallelism, and why can they not be hidden behind computation?</summary>

64, two per layer. Each one sits between an operation that produces a partial result and the next operation, which needs the sum. There is nothing to compute in the meantime.

</details>

<details>
<summary><b>5.</b> Why is tensor parallelism usually limited to the GPUs inside one machine?</summary>

It communicates on every layer and has to wait each time, so it needs the fastest link there is. Across a datacenter network every one of those waits would be long.

</details>

<details>
<summary><b>6.</b> A serving cluster has 8 GPUs and a model that needs at least 4 to hold a request and its cache. What are the two possible plans, and what does each optimize?</summary>

One group of 8 gives each request the lowest latency. Two groups of 4 serve two batches at once and get more tokens per second out of the machine, at a higher latency per request.

</details>

<details>
<summary><b>7.</b> Find the flaw: "Tensor parallelism splits every weight N ways, so memory per GPU is exactly 1/N."</summary>

The layer norms, the embeddings and any bias added after an all-reduce are kept whole on every GPU, and so is the residual stream between layers. Memory falls with N, but not to exactly 1/N.

</details>

## What to remember

- Tensor parallelism cuts the weight matrices themselves. Every GPU holds a slice of
  every layer.
- A column split needs the whole input and yields a slice of the output. A row split
  needs a slice of the input and yields a partial sum.
- Columns then rows: two layers for one all-reduce. In a transformer, two all-reduces
  per block.
- It is the only strategy that divides activations, and the only one that speeds up a
  single request.
- Its all-reduce is on the critical path. Keep the group small and on the fastest link.
- For serving, memory sets the smallest group, latency sets the degree, and traffic
  sets the number of replicas.
