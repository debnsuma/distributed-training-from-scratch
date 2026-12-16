# Data parallelism

![In plain words: Give every GPU a full copy of the model and a different slice of the data. After each step they average what they learned. Simple, and the network decides how well it scales.](../assets/callouts/04-data-parallelism-plain-words.svg)

The model fits on one GPU. You have eight. The most natural thing to do is put a copy
on each, give each a different slice of the batch, and combine what they learn.

![Same model everywhere, different data on each GPU](../assets/diagrams/data-parallel.svg)

This is data parallelism, and it is the first thing to reach for because it does not
change the model at all. It only changes how much data each GPU sees and how often the
GPUs talk.

## Skill map

What this module teaches, one line per skill. Rate yourself on each before you
start and again at the end: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Explain what data parallelism replicates, what it splits, and why the result is still ordinary gradient descent |
| 2 | Choose a per-GPU batch size and use gradient accumulation to go beyond it |
| 3 | Implement gradient synchronization naively, with hooks, and with DDP |
| 4 | Read a GPU trace to see whether communication overlapped with computation |
| 5 | Explain why scaling efficiency falls as GPUs are added |
| 6 | Tune DDP's bucket size and bucket view, and say what each trades |

## The idea

Split the batch into one slice per GPU. Every GPU holds a complete, identical copy of
the model and runs the forward and backward pass on its own slice. Because the slices
differ, so do the gradients.

Before anyone updates their weights, the gradients are averaged across all the GPUs.
Every copy then applies the same averaged gradient, so every copy stays identical. That
averaging step is the whole mechanism.

The number of GPUs the batch is split across is the **degree** of data parallelism.

It is still ordinary mini-batch gradient descent. A mini-batch gradient is an average
over examples. Data parallelism computes that average in pieces on different machines
and then averages the pieces. The optimizer cannot tell the difference, which is why
data parallelism does not change what is learned.

## Choosing the batch size

Each GPU now has its own batch, and its size pulls in two directions.

| A small batch per GPU | A large batch per GPU |
|---|---|
| Finishes quickly | Takes longer per step |
| Synchronizes more often for the same amount of data | Synchronizes less often |
| Noisier gradient | Smoother gradient |
| Little activation memory | Activation memory grows with the batch |

The usual answer is the largest batch that fits comfortably in one GPU's memory.

When that is still smaller than you want, **gradient accumulation** fills the gap.

![Four small batches, one optimizer step](../assets/diagrams/grad-accumulation.svg)

Split the batch into micro-batches, run them one after another, and add up the
gradients before stepping. Only one micro-batch of activations is ever in memory. And
since the GPUs only need to agree when the optimizer steps, they synchronize once per
step, not once per micro-batch.

The effective batch is then `batch per GPU x accumulation steps x GPUs`.

### A worked example

Four decisions, in this order.

1. **How much data per update:** Papers on models like yours are the usual guide. Say
   the target is 4 million tokens per optimizer step.
2. **How long a sequence:** Say 4,096 tokens. The target is then
   4,000,000 / 4,096 = 977 sequences per step.
3. **How many sequences fit on one GPU:** Found by trying. Say 4.
4. **Fill the gap:** With 32 GPUs one pass handles 4 x 32 = 128 sequences.
   977 / 128 = 7.6, so accumulate over 8 passes, which gives
   1,024 sequences per step.

Add GPUs first and accumulate second. More GPUs work at the same time. Accumulation
steps happen one after another, so each one makes the step longer.

## Synchronizing with all-reduce

The averaging is done by an **all-reduce**. Every GPU contributes its gradient, and
every GPU ends with the sum.

![Only one of these scales](../assets/diagrams/scaling.svg)

Sending every gradient to every other GPU would work, but the traffic would grow with
the square of the GPU count. Collective libraries such as NCCL arrange the GPUs in a
ring or a tree so that each one sends a fixed amount no matter how many there are.

What cannot be avoided is that the amount is proportional to the model. Every step,
every GPU sends and receives roughly two full copies of the gradient. That cost is
there on every step, and it does not shrink when the batch does.

## Overlapping communication with computation

The straightforward step runs forward, then backward, then the all-reduce, then the
optimizer. While the all-reduce runs, the GPU has nothing to compute.

![Send each gradient the moment it exists](../assets/diagrams/wait-free.svg)

Backpropagation does not produce all its gradients at once. It works from the last
layer back to the first. The last layer's gradient is finished while most of the
backward pass is still ahead.

So send it immediately. Each layer's all-reduce starts as soon as that layer's gradient
exists and runs while the earlier layers are still being computed. This is **wait-free
backpropagation**.

![Hiding communication behind computation](../assets/diagrams/dp-overlap.gif)

The idea relies on computing and communicating using different hardware. Between
machines that is true: the math runs on the GPU and the bytes travel through a network
card, so both can be busy at once. Notebook 3 checks what happens inside a single
machine, where it is not.

## Where it stops scaling

Adding GPUs divides the compute per step. It does not divide the synchronization. As
the degree grows there is less and less backward pass to hide the all-reduce behind,
and eventually the network takes longer than the math. Past that point more GPUs add
communication faster than they add throughput.

The traffic is also bursty. All the GPUs synchronize at the same moment in every step,
so the network sees short spikes with quiet gaps between them, and has to be built for
the spikes.

For these reasons data parallelism is used at a moderate degree and combined with
strategies that split the model itself.

## Notebook 1, data parallelism from scratch

[`01_data_parallelism_from_scratch.ipynb`](01_data_parallelism_from_scratch.ipynb)
benchmarks four training scripts against each other. The scripts are in
`src/from_scratch/`, and the whole sweep is one command:

```bash
cd 04-data-parallelism/src/from_scratch
uv run python run_benchmarks.py
```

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

The interleaved version moves the all-reduce into a hook that PyTorch calls the moment
a parameter's gradient is complete:

```python
def on_grad(param):
    pending.append(dist.all_reduce(param.grad, async_op=True))

for param in model.parameters():
    param.register_post_accumulate_grad_hook(on_grad)
```

Speedup over one GPU, measured here on 4 GPUs:

| model | parameters | 1 GPU, s per epoch | naive, 4 GPUs | interleaved, 4 GPUs | DDP, 4 GPUs |
|---|---|---|---|---|---|
| small | 1M | 0.04 | 0.54x | 0.54x | 0.59x |
| medium | 8M | 0.11 | 1.24x | 1.17x | 1.45x |
| large | 35M | 0.41 | 1.94x | 2.28x | 2.06x |
| xlarge | 52M | 0.59 | 2.07x | 2.44x | 2.16x |

![Speedup over a single GPU](../assets/results/04-data-parallelism/01_data_parallelism_from_scratch-2.png)

Read down the table. The smallest model gets slower with more GPUs, because each GPU
has so little math to do that synchronizing costs more than splitting saves. The larger
the model, the closer the speedup gets to the GPU count. Data parallelism needs enough
compute per step to pay for its communication.

![Throughput in samples per second](../assets/results/04-data-parallelism/01_data_parallelism_from_scratch-6.png)

## Notebook 2, data parallelism at scale

[`02_data_parallelism_at_scale.ipynb`](02_data_parallelism_at_scale.ipynb) takes the
same four modes to every GPU on the machine and adds three levers. The scripts are in
`src/at_scale/`. The sweep takes about 35 minutes on eight GPUs:

```bash
cd 04-data-parallelism/src/at_scale
uv run python run_benchmarks.py
```

**Mixed precision:** Under `torch.autocast` the gradients are half the size, so the
all-reduce moves half the bytes, and the math itself is faster on tensor cores.

**Gradient accumulation:** Several micro-batches, one synchronization. With DDP the
accumulation steps must run inside `model.no_sync()`, or every micro-batch pays for an
all-reduce it did not need.

**The profiler:** Each mode is traced with `torch.profiler` and exported for
`chrome://tracing`.

Scaling of the xlarge model (726M parameters) in fp32, as speedup over
one GPU:

| GPUs | naive | interleaved | DDP | efficiency |
|---|---|---|---|---|
| 2 | 1.86x | 1.89x | 1.85x | 94% |
| 4 | 3.53x | 3.67x | 3.49x | 92% |
| 8 | 6.13x | 6.55x | 6.01x | 82% |

![Scaling from one GPU to all of them](../assets/results/04-data-parallelism/02_data_parallelism_at_scale-2.png)

On 8 GPUs the best mode reaches 6.5x. The efficiency column is that
speedup divided by the GPU count, and it falls as GPUs are added. That is the limit
from the section above, measured.

Mixed precision is the largest single lever. One epoch of the xlarge model on one
GPU takes 15.1 s in fp32 and 1.3 s under autocast.

It also changes the scaling picture, and the right-hand panel above shows how. Under
autocast the same model reaches only 1.6x on 8 GPUs. The math got
12 times faster and the synchronization did not, so there is far less
compute per step to pay for the communication. Making the compute cheaper is exactly
what makes the network the bottleneck.

![FP32 against mixed precision](../assets/results/04-data-parallelism/02_data_parallelism_at_scale-1.png)

![Effect of gradient accumulation](../assets/results/04-data-parallelism/02_data_parallelism_at_scale-3.png)

## Notebook 3, watching the overlap

[`03_watching_the_overlap.ipynb`](03_watching_the_overlap.ipynb) asks a narrower
question. Wait-free backpropagation is supposed to hide the all-reduce. Does it, on
this machine?

It trains one model three ways, records every kernel the GPU ran, and draws math and
network on the same clock. Each way is one script in `src/overlap/`:

```bash
cd 04-data-parallelism/src/overlap
uv run python -m torch.distributed.run --nproc_per_node 2 naive.py
uv run python -m torch.distributed.run --nproc_per_node 2 hooks.py
uv run python -m torch.distributed.run --nproc_per_node 2 ddp.py 25 view
```

![Compute and network kernels, from the trace](../assets/results/04-data-parallelism/03_watching_the_overlap-1.png)

The top panel is the naive step: the math stops, then the network starts. In the middle
panel, hand-written gradient hooks start each all-reduce as its gradient completes, and
both lanes are solid at once. That is the diagram above, drawn by the GPU.

The bottom panel is PyTorch DDP. Its sends are inside the backward pass too, but the
compute lane is broken into bursts that fall between them. The two lanes take turns.

| Version | ms per step |
|---|---|
| Waiting | 42.2 |
| Wait-free, by hand | 35.1 |
| Wait-free, DDP defaults | 45.0 |
| Wait-free, DDP with `gradient_as_bucket_view=True` | 42.2 |

By hand, the overlap saves 17% of the step. It does not save
more because, inside one machine, NCCL moves data with a CUDA kernel that shares the
GPU with the math. Between machines, where the bytes are on a wire, there is more idle
time to recover.

DDP with its defaults is slower than not overlapping at all. Before every all-reduce it
copies the gradient into a bucket, and afterwards it copies it back. This model is forty
64 MB layers, so that is a great deal of copying. `gradient_as_bucket_view=True` removes
the copies.

![Step time for every variant](../assets/results/04-data-parallelism/03_watching_the_overlap-2.png)

This is the worst case for bucket overhead, not a verdict on DDP. Real models have many
small tensors, and bucketing is what keeps the number of sends manageable. The lesson is
narrower and more useful: a trace shows whether an optimization happened, and only a
timing shows whether it helped.

## Test yourself

Answer each one out loud or on paper before you open it. A question you cannot
answer points at the section to read again.

<details>
<summary><b>1.</b> A dataset has 4 million tokens and one GPU can process 4,000 per step. How many steps is an epoch on one GPU, and on 32 GPUs with data parallelism?</summary>

1,000 steps on one GPU. On 32 GPUs each step covers 128,000 tokens, so an epoch is 32 steps, rounding up.

</details>

<details>
<summary><b>2.</b> Those 32 GPUs need an effective batch of 512,000 tokens. How many gradient accumulation steps is that?</summary>

Four. Each micro-step covers 128,000 tokens across the cluster, and four of them make 512,000.

</details>

<details>
<summary><b>3.</b> Data parallelism does not change what the model learns. Why not?</summary>

A mini-batch gradient is an average over examples. Data parallelism computes that average in pieces on different GPUs and averages the pieces. The optimizer receives the same gradient it would have from the whole batch.

</details>

<details>
<summary><b>4.</b> Mixed precision made each step much faster and made scaling across GPUs worse. Explain.</summary>

The compute per step shrank and the all-reduce did not shrink in proportion, so communication became a larger share of the step. Each added GPU then saves less.

</details>

<details>
<summary><b>5.</b> A trace shows all-reduces inside the backward pass, and the step is no faster than the naive version. Give two reasons that can happen.</summary>

The communication may share the GPU with the math, as NCCL does inside one machine, so the two take turns. Or the framework may add work of its own, as DDP does when it copies gradients into buckets.

</details>

<details>
<summary><b>6.</b> Why does data parallelism stop scaling at a few dozen GPUs?</summary>

Adding GPUs divides the compute per step but not the synchronization. There is less and less backward pass to overlap it with, until the network takes longer than the math.

</details>

## What to remember

- Data parallelism copies the model to every GPU and splits the batch. An all-reduce
  averages the gradients so every copy takes the same step.
- It is the same math as mini-batch gradient descent, so it does not change what is
  learned.
- The cost is the all-reduce, and it is proportional to the size of the model.
- Wait-free backpropagation sends each gradient as soon as it exists. The slower the
  link, the more it recovers.
- DDP's defaults copy every gradient twice. `gradient_as_bucket_view=True` avoids it.
- Gradient accumulation and mixed precision both cut the communication per unit of
  work.
- Scaling efficiency falls as GPUs are added. Past a few dozen, data parallelism needs
  help.
