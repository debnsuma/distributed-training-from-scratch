# Tensor parallelism

![In plain words: Every large table of numbers in the model is cut into strips, one strip per GPU. Each GPU does its share of every multiplication, and the GPUs add their shares together.](../assets/callouts/06-tensor-parallelism-plain-words.svg)

Sharding the state of a model across GPUs makes the weights fit, but each layer must
still exist in full on one GPU while it runs, together with the activations it produces.
Tensor parallelism (TP) removes that limit. It cuts each weight matrix into slices,
gives every GPU one slice of every layer permanently, and has the GPUs compute each
layer together. The number of GPUs that share one model is the TP degree, written TP=N.

On this machine (A100 GPUs joined by NVLink), a 1B model trained at
TP=8 peaks at 3.0 GB per GPU, where a single GPU needs
19.4 GB. The step is only 1.4x
shorter, not 8x, because the GPUs wait for each other inside every layer. The same
split serves a 133 GB model that does not load on one 79 GB GPU.
This page builds the technique from one matrix product up to a transformer, trains with
it, and then serves with it. Figure 1 shows what it divides that the other
techniques leave whole.

![Only tensor parallelism splits the activations](../assets/diagrams/tp-split.svg)

<sub><b>Figure 1.</b> What one GPU holds under data parallelism, ZeRO-3 and tensor parallelism. A full bar is the whole of that kind of state and a short bar is a 1/N share. Tensor parallelism is the only one of the three that shortens the bar for activations.</sub>

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Split a matrix product by columns and by rows, and name the collective each needs |
| 2 | Explain why columns then rows runs two layers for one all-reduce |
| 3 | Apply the split to attention and to the feed-forward network |
| 4 | Count the all-reduces in a model and say why they cannot be overlapped |
| 5 | Compare what data parallelism, ZeRO-3 and tensor parallelism each divide |
| 6 | Size the memory for training and for serving under tensor parallelism |
| 7 | Split a fixed set of GPUs between tensor-parallel degree and replicas |

## Where it fits

Tensor parallelism is the only way to spread a model across GPUs that works inside a
single layer. The table below compares the three ways by what each GPU holds and what
is divided.

| | What each GPU holds | What is divided |
|---|---|---|
| Data parallelism | the whole model, part of the batch | the data |
| Splitting by layer | some of the layers, all of each one | the depth of the model |
| Tensor parallelism | a slice of every layer | the width of every layer |

Splitting by layer does not help when one layer is too large on its own. In a model with
hundreds of billions of parameters, a single projection matrix can be larger than the
memory of one GPU. Tensor parallelism is also called intra-layer model parallelism for
this reason.

One cut saves memory in four places. A GPU that holds a slice of a weight matrix
computes gradients only for that slice, and its optimizer keeps state only for that
slice. Weights, gradients and optimizer state therefore shrink together. Each GPU also
produces only its share of the output of a split layer, so the activations inside those
layers shrink too.

ZeRO-3, the third stage of the Zero Redundancy Optimizer (ZeRO), also leaves each GPU
with a fraction of the weights. The difference lies in how a layer runs. ZeRO-3 rebuilds
the whole layer on every GPU before running it. That moves a lot of data, but the
transfer can start early and take its time. Tensor parallelism never rebuilds a layer.
It moves less data far more often, and nothing proceeds until each exchange finishes.

The link between the GPUs therefore matters more here than for the other techniques.
Inside one machine the GPUs are usually joined directly by NVLink. Between machines the
path is a network such as InfiniBand or Ethernet, which is slower. Tensor parallelism
belongs on the fast links.

## One matrix product

A single matrix product can be split across GPUs in two ways: by the columns of the
weight or by its rows. A linear layer computes `Y = X W`, and matrix multiplication is
where nearly all the work in a neural network goes. If this one product can be split,
almost everything can. The example throughout is a 4 by 2 input and a 2 by 2 weight:

```text
X = [0, 1]        W = [10, 30]        Y = X W = [ 20,  40]
    [2, 3]            [20, 40]                  [ 80, 180]
    [4, 5]                                      [140, 320]
    [6, 7]                                      [200, 460]
```

The two subsections give half of `W` to each of two GPUs, first by columns and then by
rows.

### Split by columns

A column split gives every GPU the whole input and leaves one slice of the output on
each GPU, as Figure 2 shows. Cut `W` into its columns and give one to each GPU. A
column of `W` produces a column of `Y`, and to compute it a GPU needs every column of
`X`.

![Split the weights by columns and the outputs sit side by side](../assets/diagrams/tp-column.svg)

<sub><b>Figure 2.</b> The 4 by 2 example with `W` split by columns across two GPUs. The input is broadcast, each GPU multiplies all of it by one column of `W`, and an all-gather places the two output columns side by side. Amber arrows use the network.</sub>

The input is therefore **broadcast**: every GPU receives all of it. Each GPU multiplies,
and an **all-gather** places the results side by side on every GPU. If only one GPU
needs the answer, a plain gather to that GPU is enough.

### Split by rows

A row split gives every GPU one slice of the input and leaves a partial sum of the whole
output on each GPU, as Figure 3 shows. Cut `W` into its rows. A row of `W` only
multiplies the matching column of `X`, so each GPU needs only that column.

![Split the weights by rows and the outputs have to be added](../assets/diagrams/tp-row.svg)

<sub><b>Figure 3.</b> The 4 by 2 example with `W` split by rows across two GPUs. The input is scattered, each GPU multiplies one column of `X` by one row of `W`, and an all-reduce adds the two full-size partial results. Amber arrows use the network.</sub>

The input is therefore **scattered**: every GPU receives one slice. The product on each
GPU has the full size of `Y`, but it is only part of the true value. An **all-reduce**
adds the parts, or a plain reduce if only one GPU needs the answer. The table below
sets the two splits side by side.

| | Column split | Row split |
|---|---|---|
| Each GPU's input | all of `X` | a slice of `X` |
| Each GPU's output | a slice of `Y` | a partial sum of all of `Y` |
| To hand out the input | broadcast | scatter |
| To assemble the output | all-gather or gather | all-reduce or reduce |

## Two layers, one all-reduce

Two stacked layers need only one all-reduce when the first is split by columns and the
second by rows. Take a feed-forward network, `Y2 = f(X W1) W2`, where `f` is an
activation applied element by element. If both layers are split by columns, there is a
collective after each one, because the output of the first layer has to be all-gathered
before the second layer can begin.

That all-gather is unnecessary. A column split leaves its output sliced across the GPUs,
and a row split takes its input sliced across the GPUs. In that order the two fit, as
Figure 4 shows.

![Columns first, rows second, and one all-reduce for two layers](../assets/diagrams/tp-mlp.svg)

<sub><b>Figure 4.</b> A two-layer network on two GPUs, with the first weight split by columns and the second by rows. The slice of the first output that a GPU computes is the slice of input its second layer needs, so the only exchange after the broadcast is one all-reduce (amber).</sub>

The output of the first layer never leaves the GPU that computed it. The activation
function is applied in place, on each slice. The only communication is one all-reduce
after the second layer.

The order matters, and Figure 5 compares the two orders. If the first layer is cut
by rows and the second by columns, the full output of the first layer has to be summed
across GPUs before the second layer can use it. That order pays for an all-reduce in the
middle and an all-gather at the end.

![The order of the two cuts decides how often the GPUs talk](../assets/diagrams/tp-order.svg)

<sub><b>Figure 5.</b> Two layers, `Y = X W1` then `Z = Y W2`, split in both orders on two GPUs. Amber steps use the network. Columns then rows needs a broadcast and one all-reduce. Rows then columns needs a scatter, an all-reduce between the layers and an all-gather at the end.</sub>

## Inside a transformer

A transformer block needs two all-reduces under tensor parallelism: one after attention
and one after the feed-forward network. Both halves of the block follow the pattern of
columns first and rows second.

### Attention

Attention splits along its heads, because the heads are independent. Attention projects
its input into queries, keys and values, cuts the result into heads, runs attention
inside each head, joins the heads and applies an output projection. A head only uses its
own queries, keys and values. If the three projections are split by columns along head
boundaries, each GPU owns whole heads and runs attention for them, softmax included,
with no communication (Figure 6).

![Attention heads are already independent](../assets/diagrams/tp-attention.svg)

<sub><b>Figure 6.</b> Attention on two GPUs with one head each. The query, key and value projections are split by columns, each GPU runs attention for its own head, and the output projection is split by rows. Nothing is exchanged until the single all-reduce (amber) after the output projection.</sub>

The output projection takes the joined heads back to the width of the model. Each GPU
has only its own heads, so that projection is split by rows. One all-reduce at the end
of attention sums the pieces.

### The whole block

The feed-forward network is the two-layer case above, so the block has two all-reduces
in total. Figure 7 marks which parts hold a slice and which hold everything. The
layer norms and the residual additions stay whole on every GPU. They are small, and they
work on the full hidden vector, which each all-reduce hands back to every GPU.

![Two all-reduces per transformer block](../assets/diagrams/tp-block.svg)

<sub><b>Figure 7.</b> One transformer block under tensor parallelism. Filled boxes hold a slice of a layer and outlined boxes hold all of it. The two amber boxes are the all-reduces, one after attention and one after the feed-forward network.</sub>

### Sequence parallelism

Sequence parallelism removes the last full copy that tensor parallelism leaves on every
GPU. Between split regions every GPU still holds the full hidden vector for every token,
because layer norm and the residual addition work across the whole width. As
Figure 8 shows, the row-split layer ends with a reduce-scatter along the token
dimension, so each GPU receives the summed output for 1/N of the tokens. Layer norm
works one token at a time and runs on that share. An all-gather brings the tokens back
together before the next column-split layer. A reduce-scatter and an all-gather
together move the same volume as the all-reduce they replace.

![Sequence parallelism splits the tokens between split layers](../assets/diagrams/tp-sequence.svg)

<sub><b>Figure 8.</b> The feed-forward half of a block with sequence parallelism on two GPUs. Outlined boxes hold 1/N of the tokens at full width, and filled boxes hold all tokens at 1/N width. An all-gather before the column split and a reduce-scatter after the row split (both amber) take the place of the all-reduce.</sub>

## What it costs

Tensor parallelism pays for its memory saving with communication inside every layer.
Three properties of that communication set the price:

- **How often:** Data parallelism synchronizes once per step. Tensor parallelism
  synchronizes after every split region of every layer.
- **How much:** Each all-reduce carries an activation. Its size is the batch size times
  the sequence length times the hidden size.
- **When:** Each all-reduce runs while the computation waits for it. This property costs
  the most.

Figure 9 shows why the timing matters. A gradient in data parallelism travels
while the backward pass continues, because nothing waits for it. In tensor parallelism
the next operation needs the summed output, so the GPU has nothing useful to do until
the all-reduce returns. The communication is on the critical path, the chain of
operations that sets the length of the step.

![A tensor-parallel all-reduce cannot hide](../assets/diagrams/tp-critical-path.svg)

<sub><b>Figure 9.</b> Timelines of one step under data parallelism and under tensor parallelism. Amber bars are all-reduces. In data parallelism the gradients travel while the backward pass continues. In tensor parallelism every layer stops until its own all-reduce returns.</sub>

Tensor parallelism is therefore used at a modest degree, usually the eight or so GPUs
inside one machine, joined by the fastest link available. It is not stretched across a
datacenter network. It is still worth its cost for two reasons. It is the only one of
the three ways that helps when a single layer is too large. It also slices the
activations as well as the weights, which frees memory for a larger batch.

## Notebook 1, tensor parallelism from scratch

[`01_tensor_parallelism_from_scratch.ipynb`](01_tensor_parallelism_from_scratch.ipynb)
builds everything above and measures it: the split product, the two parallel layers, a
block small enough to count, and a 1B training run. The scripts are in
`src/tp/`.

```bash
cd 06-tensor-parallelism/src/tp
uv run python -m torch.distributed.run --nproc_per_node 2 matmul.py
uv run python -m torch.distributed.run --nproc_per_node 2 tiny_block.py
uv run python -m torch.distributed.run --nproc_per_node 8 train.py
uv run python -m torch.distributed.run --nproc_per_node 2 inspect_splits.py
uv run python -m torch.distributed.run --nproc_per_node 8 measure_allreduce.py
```

### The matrix product on two GPUs

`matmul.py` runs the 4 by 2 example with real collectives and checks every split against
the unsplit product. Under the row split, the two ranks compute

```text
rank 0: [[0, 0], [20, 60], [40, 120], [60, 180]]
rank 1: [[20, 40], [60, 120], [100, 200], [140, 280]]
```

and the all-reduce adds them into `[[20, 40], [80, 180], [140, 320], [200, 460]]`, the
product computed on one GPU. The script asserts that all three splits match.

### The two layers

`layers.py` turns the two splits into replacements for `nn.Linear`. Each keeps one slice
of the weight of an ordinary layer:

```python
class ColumnParallelLinear(nn.Module):
    def forward(self, x):
        return F.linear(CopyToParallel.apply(x), self.weight, self.bias)


class RowParallelLinear(nn.Module):
    def forward(self, x):
        out = ReduceFromParallel.apply(F.linear(x, self.weight))
        return out if self.bias is None else out + self.bias      # the bias is added once, after the sum
```

Two helper functions carry the communication, and each works in one direction only, as
the table below shows.

| Function | Forward | Backward |
|---|---|---|
| `CopyToParallel`, before a column split | nothing | all-reduce the gradient |
| `ReduceFromParallel`, after a row split | all-reduce the output | nothing |

The backward all-reduce is easy to miss. The same input feeds a different slice of the
weights on every GPU, and each slice returns only its own piece of the gradient of that
input. The true gradient is the sum.

### A block you can count

`tiny_block.py` shows that a split block keeps slightly more than its 1/N share on each
GPU. It splits a block with a hidden size of 4, two heads and a feed-forward width of 16
across two GPUs. The whole block has 228 parameters and each GPU ends up with 124: the
matrices halve exactly, and the two layer norms and one bias stay whole. The output
matches the unsplit block to floating-point rounding.
[`WALKTHROUGH.md`](WALKTHROUGH.md) computes the same block by hand.

### Training a 1B model

`train.py` shows that tensor parallelism lowers memory at every degree and shortens the
step by far less than the degree. It builds a GPT, swaps every block for its split
version, and trains it. Every rank gets the same batch, and nothing synchronizes
gradients at the end of the step. The table below has one row per degree, and
Figure 10 plots the same runs.

| degree | share of the weights | peak GB per GPU | forward ms | backward ms | update ms | ms per step | time inside all-reduce | final loss |
|---|---|---|---|---|---|---|---|---|
| TP=1 | 100% | 19.4 | 19 | 34 | 50 | 103 | 0% | 4.456 |
| TP=2 | 52% | 10.0 | 19 | 33 | 26 | 78 | 20% | 4.456 |
| TP=4 | 27% | 5.3 | 19 | 35 | 15 | 68 | 28% | 4.456 |
| TP=8 | 15% | 3.0 | 27 | 36 | 9 | 72 | 44% | 4.456 |

![Memory, step time, network share and loss at each degree](../assets/results/06-tensor-parallelism/01_tensor_parallelism_from_scratch-1.png)

<sub><b>Figure 10.</b> Training the 1B model on this machine at each TP degree: peak memory per GPU, time per step, share of the step inside all-reduce, and loss. From TP=1 to TP=8, peak memory falls from 19.4 GB to 3.0 GB per GPU, the step gets 1.4x shorter, the all-reduce share rises to 44%, and the loss does not change.</sub>

- **The loss is identical at every degree:** Splitting a layer across GPUs does not
  change what the layer computes.
- **Memory falls, but not as 1/N:** The embeddings, the head, the layer norms and the
  residual stream are whole on every GPU.
- **Step time improves by far less than the degree:** The optimizer update shrinks,
  because each rank updates only its own weights. The forward and backward passes do
  not: the smaller matmuls are paid for in all-reduces, which by TP=8 are
  44% of the step. The shortest step was at
  TP=4, 1.5x shorter than one GPU.
  At TP=8 it is 1.4x shorter, not 8x.

### Which weights are split

`inspect_splits.py` shows that the split reaches every matrix of a block and none of its
small vectors. It lists each tensor of one block with its shape in the whole block and
on one GPU. The six matrices are cut. The four layer-norm vectors and the bias of the
down projection stay whole, and inside a block they are a negligible share. What keeps
the share of the model on one GPU above 1/N sits outside the blocks: the embeddings and
the output head.

### What one all-reduce costs

`measure_allreduce.py` times a single all-reduce at several payload sizes on this
machine. Read down a column of the table below to see how the time grows with the
payload.

| payload | TP=2, microseconds | TP=8, microseconds |
|---|---|---|
| 1 thousand elements | 68 | 157 |
| 64 thousand elements | 63 | 141 |
| this model, 4 x 255 tokens x 2048 | 110 | 194 |
| a larger model, 8 x 2048 tokens x 4096 | 883 | 1,348 |

A small all-reduce is not free, because starting a collective has a fixed price. The
script then compares the all-reduce with the matrix multiplication (matmul) it follows,
the up projection of the feed-forward network. In the last column of the next table, a
value above 1.0x means the all-reduce takes longer than the matmul.

| degree | up projection on one rank, microseconds | all-reduce of the block output, microseconds | all-reduce against the matmul |
|---|---|---|---|
| TP=2 | 153 | 114 | 0.7x |
| TP=8 | 56 | 159 | 2.8x |

The matmul gets cheaper as the degree rises, because each rank multiplies by a narrower
slice. The all-reduce carries the same full-width output across more ranks. That ratio
is why efficiency falls with the degree.

### The PyTorch version

PyTorch ships tensor parallelism as
[`torch.distributed.tensor.parallel`](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html).
A plan names the layers to split by columns and the layers to split by rows:

```python
model = parallelize_module(model, mesh, {"up": ColwiseParallel(), "down": RowwiseParallel()})
```

## Notebook 2, tensor parallelism for inference

[`02_tensor_parallelism_for_inference.ipynb`](02_tensor_parallelism_for_inference.ipynb)
applies tensor parallelism to serving a model too large for one GPU. It measures how the
degree trades the latency of one request against the throughput of the machine.

```bash
cd 06-tensor-parallelism/src/inference
uv run python -m torch.distributed.run --nproc_per_node 4 serve.py 4
uv run python -m torch.distributed.run --nproc_per_node 8 serve.py 4
```

The second command launches 8 ranks with a degree of 4, which makes two replicas.

### Why inference is different

For serving, tensor parallelism is the only technique on this page that fits a model too
large for one GPU. Serving has no gradients and no optimizer, so state sharding has only
the weights to work with, and gathering a layer for every token is far too slow. A copy
of the model on every GPU does not help when one copy does not fit. Tensor parallelism
splits the model across a group permanently. It is also the only technique here that
makes a single request finish sooner, because every GPU in the group works on that same
request.

An inference server holds two things in GPU memory: the weights and the key-value (KV)
cache, the keys and values each layer keeps so that later tokens can reuse them. Tensor
parallelism divides both. The KV cache is divided because each GPU caches only the heads
it owns.

### The model

The notebook builds a model with the shape of Qwen2.5-72B: 80 layers, a hidden size of
8192, and 64 attention heads that share 8 key and value heads. Its weights are random,
because memory and timing depend on the shapes and not on the values. It is built one
slice at a time, so there is nothing to download and no rank ever holds the whole model.
In bf16, which stores each value in 2 bytes, the weights take 133 GB. Each
GPU here has 79 GB.

### Across 2, 4 and 8 GPUs

The model does not load on one GPU, and a group that loads it does not always have room
to serve it. The table below gives the memory and the time to the first token for a
single group at each degree, and Figure 11 plots them.

| degree | weights per GPU | free per GPU | first token | serving load |
|---|---|---|---|---|
| TP=2 | 68 GB | 11 GB | 371 ms | loads, cannot serve |
| TP=4 | 35 GB | 44 GB | 229 ms | serves |
| TP=8 | 19 GB | 61 GB | 164 ms | serves |

![Where the GPU memory goes, and how long one request waits](../assets/results/06-tensor-parallelism/02_tensor_parallelism_for_inference-1.png)

<sub><b>Figure 11.</b> One tensor-parallel group serving the 133 GB model on this machine: the memory of one GPU, and the time to the first token of one request. At TP=2 the weights take 68 GB of each 79 GB GPU. The first token takes 371 ms at TP=2 and 164 ms at TP=8.</sub>

- **Loading is not serving:** At the smallest degree that fits, the weights fill the
  GPU. There is no room left for the KV cache of a real batch.
- **Latency falls as the degree rises:** Each GPU multiplies smaller matrices for the
  same request.
- **It does not fall in proportion:** The two all-reduces per layer are still there,
  across more ranks.

### Eight GPUs, three ways

The same GPUs can form one large group or several small ones, as Figure 12 shows.
Each group holds a full copy of the model and serves different requests.

![Tensor parallel inside a group, replicas across groups](../assets/diagrams/tp-layout.svg)

<sub><b>Figure 12.</b> Eight GPUs arranged as two replicas of the model, each split four ways. One request is split across the GPUs of a group, with an all-reduce on every layer (amber). Different requests go to different replicas.</sub>

The table below gives the latency and the throughput of each plan, and Figure 13
plots them.

| plan | first token | tokens per second | serving load |
|---|---|---|---|
| 1 x TP=8 | 164 ms | 7,806 | serves |
| 2 x TP=4 | 230 ms | 10,278 | serves |
| 4 x TP=2 | 376 ms | 12,018 | loads, cannot serve |

![Latency and throughput for each plan](../assets/results/06-tensor-parallelism/02_tensor_parallelism_for_inference-2.png)

<sub><b>Figure 13.</b> 8 GPUs on this machine serving the 133 GB model under each plan: the time to the first token of one request, and the tokens per second of all replicas together. Smaller groups make each request wait longer and raise the total throughput: 1 x TP=8 gives 164 ms and 7,806 tokens per second, and 4 x TP=2 gives 376 ms and 12,018.</sub>

The two measures move in opposite directions. A large group answers each request fastest
and works on one batch at a time. Small groups are slower per request, and there are
more of them, so the total throughput goes up.

The last column of the table sets a floor. A group has to hold the model with room left
for its KV cache. A plan that cannot hold a serving load is not an option, whatever its
tokens per second. In practice the degree is chosen first, from the promised latency and
the memory a request needs, and replicas are added after that until the traffic is
covered.

## How it combines

Tensor parallelism is rarely used alone. The usual arrangement puts it inside a machine,
where the link is fast, and puts a technique that communicates less often between
machines. The table below compares the three techniques on the properties that decide
where each one goes.

| | Data parallelism | ZeRO-3 | Tensor parallelism |
|---|---|---|---|
| Divides | the batch | where state is stored | every layer |
| Weights per GPU | all | 1/N | about 1/N |
| Activations per GPU | all of its batch | all of its batch | about 1/N |
| Communicates | once per step | twice per layer | twice per layer |
| Can overlap with compute | yes | partly | no |
| Good across machines | yes | yes | no |

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> A two-layer network computes `Z = (X W1) W2` on two GPUs. Method A splits `W1` by columns and `W2` by rows. Method B splits `W1` by rows and `W2` by columns. Which collectives does each need for the input and the output?</summary>

Method A: broadcast `X`, and reduce or all-reduce the partial outputs. Method B: scatter `X`, and gather or all-gather the output columns.

</details>

<details>
<summary><b>2.</b> In those two methods, how much data has to be exchanged between the layers?</summary>

Method A: none. The slice of the first layer's output on each GPU is the input its slice of the second layer needs. Method B: the first layer leaves partial sums, and the second layer needs the whole result on both GPUs, so the activations between the layers have to be all-reduced.

</details>

<details>
<summary><b>3.</b> ZeRO-3 and tensor parallelism both leave each GPU holding 1/N of the weights. What does tensor parallelism divide that ZeRO-3 cannot?</summary>

The activations. Under ZeRO-3 every GPU still runs each layer in full. Under tensor parallelism each GPU computes only its slice of a layer, so the activations inside the layer are sliced too.

</details>

<details>
<summary><b>4.</b> A model has 32 layers. How many all-reduces does one forward pass make under tensor parallelism, and why can they not be hidden behind computation?</summary>

64, two per layer. Each all-reduce sits between an operation that produces a partial result and the next operation, which needs the sum. The GPU has nothing to compute in the meantime.

</details>

<details>
<summary><b>5.</b> Why is tensor parallelism usually limited to the GPUs inside one machine?</summary>

It communicates on every layer and has to wait each time, so it needs the fastest link available. Across a datacenter network each of those waits is long.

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
  every layer and a slice of the activations inside it.
- A column split needs the whole input and yields a slice of the output. A row split
  needs a slice of the input and yields a partial sum. Columns then rows gives two
  layers for one all-reduce, and a transformer block needs two all-reduces.
- On this machine, training the 1B model at TP=8 lowers peak memory
  from 19.4 GB to 3.0 GB per GPU and shortens the
  step 1.4x, with 44% of
  the step spent inside all-reduce.
- Tensor parallelism is the only technique here that divides activations, and the only
  one that speeds up a single request.
- For serving, memory sets the smallest group, latency sets the degree, and traffic
  sets the number of replicas.

These results say where tensor parallelism belongs. Use it when a layer or its
activations do not fit on one GPU, or when one request has to finish sooner. Its
all-reduce is on the critical path, so keep the group small and on the fastest link, and
expect the step to shorten by far less than the degree. Every run here
stays inside one machine with NVLink. How much tensor parallelism loses on a slower
network between machines is not measured here and needs measurement.
