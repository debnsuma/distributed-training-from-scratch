# Data parallelism

![In plain words: Every GPU gets a full copy of the model and a different slice of the batch. After each step the GPUs average their gradients, so the network decides how well the method scales.](../assets/callouts/04-data-parallelism-plain-words.svg)

A model that fits on one GPU still trains slowly on one GPU while the others sit idle.
Data parallelism puts a full copy of the model on every GPU, gives each copy a different
slice of the batch, and averages the gradients before every update, as
Figure 1 shows. PyTorch ships the technique as `DistributedDataParallel`
(DDP). On this machine, where NVLink joins the GPUs, the xlarge
model (726M parameters) trains 6.5x faster on 8 GPUs than
on one in 32-bit floats (fp32). This page explains the technique, walks through the three
notebooks, and reports two measurements that contradict the textbook account: mixed
precision makes the scaling worse, and DDP's default overlap makes a step slower.

![Same model everywhere, different data on each GPU](../assets/diagrams/data-parallel.svg)

<sub><b>Figure 1.</b> One step of data parallelism on three GPUs. Each GPU holds a full copy of the model, runs the forward pass and the backward pass on its own slice of the batch, and produces its own gradient. An all-reduce over the network, drawn in amber, averages the gradients, so every copy takes the same optimizer step and the copies stay identical.</sub>

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Explain what data parallelism replicates and what it splits |
| 2 | Explain why the result is still mini-batch gradient descent |
| 3 | Choose a batch size per GPU and extend it with gradient accumulation |
| 4 | Synchronize gradients three ways: naively, with hooks, and with DDP |
| 5 | Read a GPU trace and say whether communication overlapped computation |
| 6 | Explain why scaling efficiency falls as GPUs are added |
| 7 | Set the bucket size and bucket view of DDP and say what each trades |

## The idea

Data parallelism replicates the model and splits the data. The batch is cut into one
slice per GPU. Every GPU holds a complete, identical copy of the model and runs the
forward pass and the backward pass on its own slice. The slices differ, so the gradients
differ too. The number of GPUs the batch is split across is the **degree** of data
parallelism.

One averaging step keeps the copies identical. Before any GPU updates its weights, the
gradients are averaged across all the GPUs. Every copy then applies the same averaged
gradient and ends the step with the same weights. Without the averaging, each copy would
drift toward its own slice of the data.

The result is still ordinary mini-batch gradient descent. A mini-batch gradient is an
average over examples. Data parallelism computes that average in pieces on different
GPUs and then averages the pieces. The optimizer receives the same gradient either way,
so data parallelism does not change what the model learns.

## Choosing the batch size

Each GPU has its own batch, and the usual choice is the largest batch that fits
comfortably in the memory of one GPU. The table compares the two directions the size
can go. Read it row by row: each row is one cost that moves when the batch grows.

| A small batch per GPU | A large batch per GPU |
|---|---|
| Finishes quickly | Takes longer per step |
| Synchronizes more often for the same amount of data | Synchronizes less often |
| Noisier gradient | Smoother gradient |
| Little activation memory | Activation memory grows with the batch |

When the largest batch that fits is still smaller than the batch you want,
**gradient accumulation** fills the gap. As Figure 2 shows, the batch is
split into micro-batches. They run one after another, and their gradients are added up
before the optimizer steps.

![Four small batches, one optimizer step](../assets/diagrams/grad-accumulation.svg)

<sub><b>Figure 2.</b> Gradient accumulation with four micro-batches. Each micro-batch produces a gradient, the gradients are added into a running sum, and the optimizer steps once on the sum. Only one micro-batch of activations is in memory at a time.</sub>

Accumulation saves memory and communication at the cost of time. Only one micro-batch of
activations is in memory at any moment. The GPUs need to agree only when the optimizer
steps, so they synchronize once per step and not once per micro-batch. The effective
batch is then `batch per GPU x accumulation steps x GPUs`.

**A worked example:** The batch is set by four decisions, taken in this order.

1. **How much data per update:** Published results on similar models are the usual
   guide. Say the target is 4 million tokens per optimizer step.
2. **How long a sequence:** Say 4,096 tokens. The target is then
   4,000,000 / 4,096 = 977 sequences per step.
3. **How many sequences fit on one GPU:** This is found by trying. Say 4.
4. **How to fill the gap:** With 32 GPUs one pass handles 4 x 32 = 128 sequences.
   977 / 128 = 7.6, so accumulate over 8 passes, which gives
   1,024 sequences per step.

Add GPUs first and accumulate second. More GPUs work at the same time. Accumulation
steps happen one after another, so each one makes the step longer.

## Synchronizing with all-reduce

An **all-reduce** does the averaging: every GPU contributes its gradient, and every GPU
ends with the sum. Its cost per GPU does not grow with the number of GPUs, but it does
grow with the size of the model. Figure 3 compares two ways to arrange the
exchange.

![Only one of these scales](../assets/diagrams/scaling.svg)

<sub><b>Figure 3.</b> Two ways to give six ranks the same sum. On the left every rank sends its buffer to rank 0, so one link carries every message and its load grows with each rank added. On the right each rank talks only to its neighbour in a ring, so every rank sends one message and receives one, however many ranks there are.</sub>

The arrangement decides how the traffic grows. Sending every gradient to every other
GPU would work, but the traffic would grow with the square of the GPU count. Collective
libraries such as the NVIDIA Collective Communications Library (NCCL) arrange the GPUs
in a ring or a tree, so each GPU sends a fixed amount no matter how many there are.

The amount stays proportional to the model. On every step, every GPU sends and receives
roughly two full copies of the gradient. That cost is paid on every step, and it does
not shrink when the batch does.

## Overlapping communication with computation

The all-reduce can run while the backward pass is still computing. The straightforward
step runs the forward pass, the backward pass, the all-reduce and the optimizer one
after another, and the GPU has nothing to compute while the all-reduce runs.
Figure 4 shows that step next to one that overlaps the two.

![Send each gradient the moment it exists](../assets/diagrams/wait-free.svg)

<sub><b>Figure 4.</b> One step on a three-layer model, with compute on the upper lane and the network on the lower lane. In the waiting version, one all-reduce runs after the whole backward pass. In the wait-free version, the all-reduce of each layer starts as soon as the backward pass finishes that layer, so the optimizer steps earlier. The numbers are layers, and the backward pass finishes the last layer first.</sub>

The overlap is possible because backpropagation does not produce all its gradients at
once. It works from the last layer back to the first, so the gradient of the last layer
is finished while most of the backward pass is still ahead. Each layer's all-reduce
starts as soon as that layer's gradient exists and runs while the earlier layers are
still being computed. This is **wait-free backpropagation**. Figure 5 animates
the same step on two GPUs.

![Hiding communication behind computation](../assets/diagrams/dp-overlap.gif)

<sub><b>Figure 5.</b> A schematic of one step on two GPUs, not a measurement. In the naive version both GPUs sit idle during a blocking all-reduce after the backward pass. In the interleaved version the same bytes travel in pieces underneath the backward pass, and the step ends earlier.</sub>

The idea relies on computing and communicating on different hardware. Between machines
that holds: the math runs on the GPU and the bytes travel through a network adapter, so
both can be busy at once. Inside a single machine it does not hold, and notebook 3
measures what happens there.

## Where it stops scaling

Adding GPUs divides the compute per step but not the synchronization. As the degree
grows, there is less backward pass to hide the all-reduce behind. Eventually the network
takes longer than the math. Past that point more GPUs add communication faster than they
add throughput.

The traffic also arrives in bursts. All the GPUs synchronize at the same moment in every
step, so the network sees short spikes with quiet gaps between them. It has to be built
for the spikes. For both reasons data parallelism is used at a moderate degree and
combined with strategies that split the model itself.

## Notebook 1, data parallelism from scratch

[`01_data_parallelism_from_scratch.ipynb`](01_data_parallelism_from_scratch.ipynb)
benchmarks four training scripts against each other and shows that data parallelism pays
off only when the model is large enough. The scripts are in `src/from_scratch/`, and the
whole sweep is one command:

```bash
cd 04-data-parallelism/src/from_scratch
uv run python run_benchmarks.py
```

The table lists the four modes. They differ only in when the all-reduce runs.

| Mode | What it does |
|---|---|
| Single GPU | The baseline. No communication. |
| Naive | Full backward pass, then a blocking all-reduce on every gradient. |
| Interleaved | A hook fires a non-blocking all-reduce as each gradient is completed. |
| PyTorch DDP | The same overlap, with gradients grouped into buckets. |

The naive version is three lines:

```python
loss.backward()                       # every gradient first
for param in model.parameters():
    dist.all_reduce(param.grad)       # then the network, blocking
optimizer.step()
```

The interleaved version moves the all-reduce into a hook. PyTorch calls the hook the
moment the gradient of a parameter is complete:

```python
def on_grad(param):
    pending.append(dist.all_reduce(param.grad, async_op=True))

for param in model.parameters():
    param.register_post_accumulate_grad_hook(on_grad)
```

The table gives the epoch time on one GPU and the speedup of each mode on 4
GPUs. Read down a column to see the effect of model size.

| model | parameters | 1 GPU, s per epoch | naive, 4 GPUs | interleaved, 4 GPUs | DDP, 4 GPUs |
|---|---|---|---|---|---|
| small | 1M | 0.04 | 0.48x | 0.51x | 0.58x |
| medium | 8M | 0.12 | 1.24x | 1.34x | 1.39x |
| large | 35M | 0.41 | 1.93x | 2.21x | 2.07x |
| xlarge | 52M | 0.59 | 2.03x | 2.42x | 2.13x |

The smallest model gets slower with more GPUs. Each GPU has so little math to do that
synchronizing costs more than splitting saves. The larger the model, the closer the
speedup gets to the GPU count, as Figure 6 shows. Data parallelism needs
enough compute per step to pay for its communication.

![Speedup over a single GPU](../assets/results/04-data-parallelism/01_data_parallelism_from_scratch-2.png)

<sub><b>Figure 6.</b> Measured speedup over one GPU for the naive, interleaved and DDP modes, one panel per model size, on up to 4 GPUs of this machine. The dotted line is ideal linear scaling. The smallest model falls below 1x, and the curves move toward the dotted line as the model grows.</sub>

Figure 7 shows the same runs as throughput, which makes the model sizes
comparable on one axis.

![Throughput in samples per second](../assets/results/04-data-parallelism/01_data_parallelism_from_scratch-6.png)

<sub><b>Figure 7.</b> Measured throughput in samples per second for every model size, mode and GPU count in the same sweep. Higher is better. The smallest model is fastest on one GPU, and the largest models are fastest on 4 GPUs.</sub>

## Notebook 2, data parallelism at scale

[`02_data_parallelism_at_scale.ipynb`](02_data_parallelism_at_scale.ipynb) takes the
same four modes to every GPU on the machine and adds three levers. Its main result is
that making the compute cheaper makes the scaling worse. The scripts are in
`src/at_scale/`. The sweep takes about 35 minutes on eight GPUs:

```bash
cd 04-data-parallelism/src/at_scale
uv run python run_benchmarks.py
```

The three levers are these.

- **Mixed precision:** Under `torch.autocast` the math runs faster on tensor cores and
  the activations are half the size. The weights and gradients stay in fp32, so the
  all-reduce moves the same bytes as before.
- **Gradient accumulation:** Several micro-batches share one synchronization. With DDP
  the accumulation steps must run inside `model.no_sync()`, or every micro-batch pays
  for an all-reduce it does not need.
- **The profiler:** Each mode is traced with `torch.profiler`, and the trace is exported
  for `chrome://tracing`.

The table gives the scaling of the xlarge model (726M parameters) in
fp32, as speedup over one GPU. The efficiency column is the best speedup in the row
divided by the GPU count.

| GPUs | naive | interleaved | DDP | efficiency |
|---|---|---|---|---|
| 2 | 1.86x | 1.89x | 1.85x | 94% |
| 4 | 3.53x | 3.67x | 3.49x | 92% |
| 8 | 6.13x | 6.55x | 6.01x | 82% |

On 8 GPUs the best mode reaches 6.5x. Efficiency falls as GPUs are
added, which is the limit from the section above, measured. The left panel of
Figure 8 shows the same fp32 scaling for DDP on every model size.

![Scaling from one GPU to all of them](../assets/results/04-data-parallelism/02_data_parallelism_at_scale-2.png)

<sub><b>Figure 8.</b> Measured speedup of DDP over one GPU for each model size, in fp32 on the left and under mixed precision on the right. The dotted line is ideal linear scaling. In fp32 the curves stay close to the line. Under mixed precision they flatten, because the compute shrinks and the synchronization does not.</sub>

Mixed precision is the largest single lever, and it changes the scaling picture. One
epoch of the xlarge model on one GPU takes 15.1 s in fp32 and 1.3 s
under autocast. Under autocast the same model reaches only 1.6x on
8 GPUs, as the right panel of Figure 8 shows. The math got
12 times faster and the synchronization did not, so there is far less
compute per step to pay for the communication. Making the compute cheaper is what makes
the network the bottleneck.

Figure 9 puts the two precisions side by side as epoch times, and
Figure 10 shows the effect of gradient accumulation.

![FP32 against mixed precision](../assets/results/04-data-parallelism/02_data_parallelism_at_scale-1.png)

<sub><b>Figure 9.</b> Measured epoch time under DDP in fp32 and under mixed precision, one panel per model size, at each GPU count. The number above each pair of bars is how many times faster mixed precision is. That advantage shrinks as GPUs are added, because the fp32 run still scales and the mixed-precision run barely does.</sub>

![Effect of gradient accumulation](../assets/results/04-data-parallelism/02_data_parallelism_at_scale-3.png)

<sub><b>Figure 10.</b> Measured epoch time under DDP with mixed precision, with one all-reduce per micro-batch (GA=1) and one all-reduce per four micro-batches (GA=4). Where both were run, the run that synchronizes less often has the shorter epoch at every GPU count.</sub>

## Notebook 3, watching the overlap

[`03_watching_the_overlap.ipynb`](03_watching_the_overlap.ipynb) tests whether wait-free
backpropagation hides the all-reduce on this machine. It does only in part: the
hand-written overlap saves 19% of the step, and DDP with its
defaults is slower than not overlapping at all.

The notebook trains one model three ways, records every kernel the GPU ran, and draws
math and network on the same clock. A kernel is one function that runs on the GPU. Each
way is one script in `src/overlap/`:

```bash
cd 04-data-parallelism/src/overlap
uv run python -m torch.distributed.run --nproc_per_node 2 naive.py
uv run python -m torch.distributed.run --nproc_per_node 2 hooks.py
uv run python -m torch.distributed.run --nproc_per_node 2 ddp.py 25 view
```

Figure 11 is the recorded trace, one panel per version. In the top panel,
the naive step, the math stops and then the network starts. In the middle panel,
hand-written gradient hooks start each all-reduce as its gradient completes, and both
lanes are solid at once. That is Figure 4, drawn by the GPU. The bottom panel is
DDP. Its sends are inside the backward pass too, but the compute lane is broken into
bursts that fall between them, so the two lanes take turns.

![Compute and network kernels, from the trace](../assets/results/04-data-parallelism/03_watching_the_overlap-1.png)

<sub><b>Figure 11.</b> Kernels recorded during one training step on two GPUs of this machine, for the waiting, hand-written wait-free and DDP versions. The upper lane of each panel is compute, the lower lane is the all-reduce, the shaded band is the backward pass, and the axis is milliseconds since the step began. Only the hand-written version keeps both lanes busy at once. Under DDP the two lanes alternate.</sub>

The table gives the step time of each version, and it is the timing that decides whether
the overlap helps.

| Version | ms per step |
|---|---|
| Waiting | 43.7 |
| Wait-free, by hand | 35.2 |
| Wait-free, DDP defaults | 45.7 |
| Wait-free, DDP with `gradient_as_bucket_view=True` | 42.3 |

By hand, the overlap saves 19% of the step. It does not save
more because, inside one machine, NCCL moves data with a CUDA kernel that shares the GPU
with the math. Between machines, where the bytes cross a network, there is more idle
time to recover.

DDP with its defaults is slower than not overlapping at all. Before every all-reduce it
copies the gradient into a bucket, and afterwards it copies it back. This model is forty
64 MB layers, so the copies move a large amount of data. Setting
`gradient_as_bucket_view=True` removes the copies. Figure 12 shows the step
time of every variant the notebook runs.

![Step time for every variant](../assets/results/04-data-parallelism/03_watching_the_overlap-2.png)

<sub><b>Figure 12.</b> Measured time per step for six ways to synchronize the same model and the same gradients on two GPUs of this machine. Shorter is better. The hand-written wait-free version is the fastest at 35.2 ms, against 43.7 ms for waiting and 45.7 ms for DDP with its defaults.</sub>

This model is the worst case for bucket overhead, so the result is not a verdict on DDP.
Real models have many small tensors, and bucketing keeps the number of sends manageable.
The lesson is narrower. A trace shows whether an optimization happened, and only a
timing shows whether it helped.

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> A dataset has 4 million tokens and one GPU can process 4,000 per step. How many steps is an epoch on one GPU, and on 32 GPUs with data parallelism?</summary>

One GPU needs 1,000 steps. On 32 GPUs each step covers 128,000 tokens, so an epoch is 32 steps, rounding up.

</details>

<details>
<summary><b>2.</b> Those 32 GPUs need an effective batch of 512,000 tokens. How many gradient accumulation steps is that?</summary>

Four. One micro-batch on every GPU covers 128,000 tokens, and four of them make 512,000.

</details>

<details>
<summary><b>3.</b> Data parallelism does not change what the model learns. Why not?</summary>

A mini-batch gradient is an average over examples. Data parallelism computes that average in pieces on different GPUs and averages the pieces. The optimizer receives the same gradient it would receive from the whole batch on one GPU.

</details>

<details>
<summary><b>4.</b> Mixed precision makes each step much faster and makes scaling across GPUs worse. Why?</summary>

The compute per step shrinks and the all-reduce does not shrink in proportion, so communication becomes a larger share of the step. Each added GPU then saves less.

</details>

<details>
<summary><b>5.</b> Find the flaw: "The trace shows every all-reduce inside the backward pass, so the step must be faster than the naive version."</summary>

A trace shows that the overlap happened. It does not show that the overlap helped. The communication can share the GPU with the math, as NCCL does inside one machine, so the two take turns. The framework can also add work of its own, as DDP does when it copies gradients into buckets. Only a timing settles it.

</details>

<details>
<summary><b>6.</b> Why does data parallelism stop scaling at a few dozen GPUs?</summary>

Adding GPUs divides the compute per step but not the synchronization. Less backward pass remains to overlap the all-reduce with, until the network takes longer than the math.

</details>

## What to remember

- Data parallelism copies the model to every GPU and splits the batch. An all-reduce
  averages the gradients, so every copy takes the same step and the model learns what it
  would learn from the whole batch on one GPU.
- The cost is the all-reduce. It is proportional to the size of the model and is paid on
  every step, whatever the batch.
- On this machine the xlarge model reaches 6.5x on 8 GPUs in fp32
  and only 1.6x under mixed precision. Efficiency falls as GPUs are
  added.
- Wait-free backpropagation sends each gradient as soon as it exists. Written by hand it
  saves 19% of the step here. DDP with its defaults is slower than
  waiting, because it copies every gradient twice. `gradient_as_bucket_view=True` removes
  the copies.

These results imply a rule for when to use the technique. Data parallelism pays when one
step holds enough compute to cover its all-reduce, so it suits large models, large
batches and fast links, and it loses on small models. Anything that makes the compute
cheaper, mixed precision included, raises the share of the step spent on the network.
Gradient accumulation lowers that share by synchronizing less often.

Two limits remain.
Scaling efficiency keeps falling, so past a few dozen GPUs data parallelism needs help
from techniques that split the model. Every GPU also still holds the whole model, so a
model that does not fit on one GPU cannot be trained this way at all.
