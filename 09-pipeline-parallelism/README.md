# Pipeline parallelism

![In plain words: The layers are dealt out in order, like stations on an assembly line. Each GPU does its layers and hands the result to the next one, and several batches are on the line at once so that no station stands idle for long.](../assets/callouts/09-pipeline-parallelism-plain-words.svg)

A model can be too deep for one GPU: its weights, its gradients, its optimizer state and
its activations together need more memory than the GPU has. Pipeline parallelism cuts
the stack of layers into consecutive pieces called stages and puts one stage on each
GPU. Only an activation crosses from one GPU to the next, and only a gradient crosses
back. On the machine used here, 8 A100 GPUs joined by NVLink, each GPU then holds a
fraction of the one-GPU memory. The speed depends on how the work is ordered, and most
of this page is about that order.

Think of a car factory. One worker who builds a whole car alone needs every tool at one
bench. An assembly line gives each station a few of the tools and passes the car along.
Figure 1 shows the same arrangement for a model: each GPU holds a run of
neighbouring layers, and the data moves down the line.

![A model cut into four stages, one per GPU](../assets/diagrams/pp-stages.svg)

<sub><b>Figure 1.</b> A model of 24 blocks cut into four stages, one per GPU. The first stage also holds the embedding, and the last holds the head and the loss. Activations travel to the right and gradients travel to the left, and only neighbouring GPUs exchange them, over the links marked in amber.</sub>

The cut alone saves memory and no time. If one batch travels down the line by itself,
three of four GPUs wait at any moment. The remedy is to split the batch into
microbatches and keep several of them on the line at once, each at a different stage.

The numbers on this page are measured on one machine with A100 GPUs joined by NVLink.
A model cut into 4 stages and fed one microbatch at a time peaks at
2.6 GB on its fullest GPU, against 8.4 GB for
the whole model on one GPU, and its step takes 2322 ms against
1970 ms. With 32 microbatches in flight the same 4 stages reach
3.25x the one-GPU throughput, where the count of idle ticks allows
3.66x. At that setting the fill and drain schedule peaks at
29.8 GB and the 1F1B schedule at 4.5 GB.
DeepSpeed's pipeline, on a model of 1.46 billion weights, reaches
3.37x on 4 stages with 16 microbatches.

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Cut a model written as a list of layers into stages, and say what crosses each cut |
| 2 | Explain why a model cut across GPUs is no faster when one microbatch travels at a time |
| 3 | Draw the timetable of a pipeline and count its ticks and its idle share |
| 4 | Use the bubble formula to predict the speedup for a given number of stages and microbatches |
| 5 | Explain why fill and drain holds every microbatch in memory, and how 1F1B avoids it |
| 6 | Check a pipeline against one GPU by comparing gradients |
| 7 | Name the two changes that turn a training script into a pipeline: `PipelineModule` and `train_batch` |
| 8 | Work out the number of microbatches in a step from two lines of the config file |
| 9 | Set up a one-GPU baseline that differs from the pipeline in nothing but the number of stages |
| 10 | Compare a measured speedup with the bubble formula and say why it falls short |

## Words you will meet

The table defines each term this page uses.

| Word | What it means here |
|---|---|
| **Block** | One transformer layer: attention followed by a feed-forward network. The model here is an embedding, 24 blocks and a head. |
| **Stage** | A run of neighbouring layers placed on one GPU. Four stages means four GPUs. |
| **Activation** | The numbers a layer produces while the model runs. A stage sends its last activation to the next stage. |
| **Forward pass** | Running the layers on an input to get an output, and at the end a loss. |
| **Backward pass** | Working back from the loss to a gradient for every weight. It reuses the activations of the forward pass. |
| **Microbatch** | A small part of the batch that travels through the stages on its own. |
| **Step** | Every microbatch of the batch, forward and backward, followed by one update of the weights. |
| **Schedule** | The order in which a stage runs its forward and backward passes. |
| **Tick** | The time one stage takes for one pass of one microbatch. A unit for counting, not a measurement. |
| **Bubble** | The ticks in which a stage has nothing it can do. |
| **Rank** | One process. Here each rank drives one GPU and holds one stage. |
| **`m`** | The number of microbatches in a step. |

## Cut the model into stages

A model written as a list of layers can be cut between any two of them. The model in
the first notebook is a small GPT: an embedding, 24 blocks and a head. It fits on one
GPU on purpose, so that a one-GPU run can supply the answer every pipeline has to
reproduce and the speed it has to beat.

A model is a chain: each layer takes the output of the layer before it. A chain can be
cut between any two layers, and the two pieces then need only one tensor to cross the
cut. On the way forward that tensor is the activation the first piece produced. On the
way back it is the gradient of the loss with respect to that activation, which has the
same shape. No weight ever crosses.

Each stage is a complete small model. It holds its own weights, computes its own
gradients and runs its own optimizer. The stage needs nothing from the others apart
from that one tensor in each direction.

## One microbatch at a time

Cutting the model lowers the memory per GPU and does nothing for speed while a single
microbatch travels alone.

The simplest way to use the stages is to send one microbatch all the way through and
back before the next one starts. The activation hops from GPU to GPU on the way
forward, and the gradient follows the same path in reverse. Figure 2 draws who is
busy when.

![One microbatch at a time, one GPU busy at a time](../assets/diagrams/pp-naive.svg)

<sub><b>Figure 2.</b> The timetable of four stages when two microbatches are sent through one at a time, with one row per GPU and time running to the right. White cells are forward passes, dark blue cells are backward passes and grey cells are idle. Exactly one GPU works in every column, so each GPU is busy a quarter of the time.</sub>

This is an assembly line with a single car on it. Each station has less to hold, so
the memory per GPU falls. The line as a whole is no faster than one worker, because
only one station works at any moment. Four GPUs do the work of one, and the hops
between them add a little time.

`whole.py` runs the whole model on one GPU, and `naive.py` cuts it over 4 GPUs and
sends 8 microbatches through one at a time. The table gives the peak memory of
the fullest GPU, the time for a step and the throughput of both. The last column is
the largest relative difference between the gradients of the run and those of one GPU.

| run | GPUs | peak GB, fullest GPU | ms a step | tokens per second | largest gradient difference |
|---|---|---|---|---|---|
| one GPU | 1 | 8.4 | 1970 | 8,315 |  |
| one microbatch at a time | 4 | 2.6 | 2322 | 7,056 | 5e-09 |

The fullest GPU of the split model holds 31% of
what the one GPU held. That is more than one share out of 4, because the first stage
also carries the embedding and the last carries the head. The step is not faster:
2322 ms against 1970 ms. The same passes run one after another,
and each hop between GPUs adds a copy.

## Several microbatches in flight

With several microbatches on the line at once, every stage has work for most of the
step.

A stage that has finished the forward pass of one microbatch is free to start the next
one. So the batch is split into `m` microbatches and they follow each other down the
line, one tick apart. On an assembly line this is the ordinary way of working: a
second car enters as soon as the first station is free.

The schedule that does this in the plainest way is called **fill and drain**. Every
stage runs all its forward passes first, which fills the pipeline, and then all its
backward passes, which drains it. Figure 3 is its timetable.

![The fill and drain timetable](../assets/diagrams/pp-fill-drain.svg)

<sub><b>Figure 3.</b> The fill and drain timetable for 4 stages and 8 microbatches, one row per GPU. White cells are forward passes, dark blue cells are backward passes and the number in a cell is the microbatch. The grey corners are the bubble: ticks in which a stage waits for the first microbatch to reach it, or has already finished.</sub>

The grey corners cannot be removed. The last stage has nothing to do until the first
microbatch has passed through every stage before it, and the first stage has nothing
to do while the last gradients are still on their way back. That idle time is the
**bubble**.

The size of the bubble follows from counting ticks. The forward half takes `m` ticks
for a stage to run its microbatches, plus `stages - 1` ticks for the first one to reach
the last stage. The backward half takes the same. Each stage is busy for `m` ticks of
each half, so the idle share is:

`bubble = (stages - 1) / (m + stages - 1)`

One GPU would need `stages x m` ticks for each half, because it runs every stage of
every microbatch itself. The pipeline needs `m + stages - 1`. The speedup over one GPU
is the ratio of the two:

`speedup = stages x m / (m + stages - 1)`

With one microbatch the speedup is 1, which is the case of the last section. With many
microbatches the bubble shrinks and the speedup approaches the number of stages.

`schedule.py` works out both timetables without running a model. For 4 stages and
8 microbatches the formula gives a bubble of 27%. The table gives
what the script counted for each schedule.

| schedule | ticks | idle share | most microbatches held, by stage |
|---|---|---|---|
| fill and drain | 22 | 27% | 8, 8, 8, 8 |
| 1F1B | 22 | 27% | 4, 3, 2, 1 |

## Fill and drain on real GPUs

The timetable becomes a program when each stage runs as its own rank.

On real GPUs each stage is its own rank. A rank receives an activation from the stage
before it, runs its layers, and sends the result to the stage after it. In the
backward half it receives a gradient from the stage after it, runs its backward pass,
and sends a gradient to the stage before it. The first stage reads the tokens instead
of receiving, and the last stage computes the loss instead of sending.

Fill and drain has a memory problem. A stage needs the activations of a microbatch
from its forward pass until its backward pass. Under fill and drain every forward pass
comes before any backward pass, so at the turning point a stage holds the activations
of all `m` microbatches at once. Picture a station that must keep a worksheet for every
car until the inspection report for that car comes back. If no report arrives until
the last car has left, the desk holds a worksheet for every car of the shift.

## One forward, one backward

Running backward passes early frees activations early, and that is the whole idea of
the second schedule.

**1F1B** stands for one forward, one backward. A stage runs a few forward passes to
fill the pipeline. From then on it alternates: one forward pass of a new microbatch,
one backward pass of an old one. Each backward pass frees the activations of its
microbatch, so a new microbatch enters only as an old one leaves. Figure 4 is the
timetable.

![The 1F1B timetable](../assets/diagrams/pp-1f1b.svg)

<sub><b>Figure 4.</b> The 1F1B timetable for 4 stages and 8 microbatches, with the same colours as the fill and drain timetable. After a short fill, each stage alternates one forward pass (white) with one backward pass (dark blue). The step takes the same number of ticks as fill and drain, and the idle ticks are spread through it.</sub>

In the picture of the station and its worksheets, the inspection reports now come back
while the shift is still running. The station files a worksheet each time a report
arrives, so the pile on the desk stops growing. The precise statement: under 1F1B a
stage holds at most `stages - index` microbatches at once, where `index` counts the
stages from 0. The last stage holds one, and the first holds as many as there are
stages. The number does not depend on `m`. Figure 5 compares the two schedules.

![Microbatches held at once by each stage](../assets/diagrams/pp-held.svg)

<sub><b>Figure 5.</b> The most microbatches each of 4 stages holds at once in a step of 8 microbatches. Under fill and drain every stage holds all 8. Under 1F1B the stages hold 4, 3, 2 and 1, and those numbers stay the same however many microbatches the step has.</sub>

1F1B does not shrink the bubble. Both schedules run the same passes and wait for the
same first microbatch, so both take `m + stages - 1` ticks for each half.
Figure 6 fills in the two timetables side by side.

![The two timetables filling in tick by tick](../assets/diagrams/pp-timetable.gif)

<sub><b>Figure 6.</b> The fill and drain timetable and the 1F1B timetable for 4 stages and 8 microbatches, filled in one tick at a time. Both finish on the same tick. Under fill and drain no backward pass starts until every forward pass is done, and under 1F1B the backward passes start as soon as the first microbatch reaches the last stage.</sub>

`pipeline.py` runs either schedule with one rank per stage. The table sets the four
runs with 8 microbatches side by side, in the same columns as before.

| run | GPUs | peak GB, fullest GPU | ms a step | tokens per second | largest gradient difference |
|---|---|---|---|---|---|
| one GPU | 1 | 8.4 | 1970 | 8,315 |  |
| one microbatch at a time | 4 | 2.6 | 2322 | 7,056 | 5e-09 |
| fill and drain | 4 | 8.4 | 740 | 22,128 | 4e-09 |
| 1F1B | 4 | 4.5 | 741 | 22,112 | 3e-09 |

Both schedules are faster than one GPU, take about the same time as each other, and
reproduce the one-GPU gradients to within rounding. They differ in memory, and the
next table gives the peak on every stage.

|  | fill and drain, peak GB | 1F1B, peak GB |
|---|---|---|
| stage 0 | 7.2 | 4.5 |
| stage 1 | 7.0 | 3.5 |
| stage 2 | 7.0 | 2.7 |
| stage 3 | 8.4 | 2.5 |

## Run the first notebook

[`01_pipeline_parallelism_from_scratch.ipynb`](01_pipeline_parallelism_from_scratch.ipynb)
builds each step above and measures it. Its scripts are in `src/pp/`, and each one runs
from a terminal:

```bash
cd 09-pipeline-parallelism/src/pp
uv run python whole.py 8
uv run python naive.py 4 8
uv run python schedule.py 4 8
uv run python -m torch.distributed.run --nproc_per_node 4 pipeline.py fill-drain 8
uv run python -m torch.distributed.run --nproc_per_node 4 pipeline.py 1f1b 8
```

The table says what each script shows.

| Script | What it shows |
|---|---|
| `pp.py` | Shared by the others: the model as a list of layers, the cut into stages, the timetable |
| `whole.py` | The whole model on one GPU, as the answer to reproduce and the speed to beat |
| `naive.py` | The model cut across GPUs with one microbatch travelling at a time |
| `schedule.py` | The timetable of both schedules, with its ticks, idle share and microbatches held |
| `pipeline.py` | One rank per stage, with the fill and drain schedule or the 1F1B schedule |

## More microbatches, smaller bubble

The formula says the speedup grows with the number of microbatches, and the two
schedules should differ only in memory. The notebook runs one GPU, fill and drain, and
1F1B from 1 to 32 microbatches. Every microbatch has the same size, so the
speedups compare tokens per second at the same number of microbatches. The table
gives the bubble, the measured and predicted speedups, and the peak memory of the
fullest GPU. Figure 7 plots the throughput.

| microbatches | bubble | speedup, fill and drain | speedup, 1F1B | speedup, formula | fill and drain, peak GB | 1F1B, peak GB |
|---|---|---|---|---|---|---|
| 1 | 75% | 1.04x | 1.04x | 1.00x | 2.2 | 2.2 |
| 2 | 60% | 1.57x | 1.57x | 1.60x | 3.1 | 2.6 |
| 4 | 43% | 2.15x | 2.15x | 2.29x | 4.8 | 4.1 |
| 8 | 27% | 2.66x | 2.66x | 2.91x | 8.4 | 4.5 |
| 16 | 16% | 3.02x | 3.02x | 3.37x | 15.5 | 4.5 |
| 32 | 9% | 3.25x | 3.25x | 3.66x | 29.8 | 4.5 |

![Throughput against microbatches](../assets/results/09-pipeline-parallelism/01_pipeline_parallelism_from_scratch-1.png)

<sub><b>Figure 7.</b> Throughput of 4 stages and of one GPU against the number of microbatches in a step. The dashed line is the one-GPU throughput times `stages x m / (m + stages - 1)`. The two schedules lie on top of each other and a little under the dashed line, and at 32 microbatches 1F1B reaches 3.25x the one-GPU throughput against 3.66x from the formula.</sub>

With one microbatch the pipeline gains nothing over one GPU, and the gain then grows
with the microbatches. The measured speedup stays a little under the formula. The
formula counts only ticks: it leaves out the time to send activations and gradients,
and it assumes every stage takes the same time for a pass. Figure 8 plots
the memory of the same runs.

![Peak memory against microbatches](../assets/results/09-pipeline-parallelism/01_pipeline_parallelism_from_scratch-2.png)

<sub><b>Figure 8.</b> Peak memory of the fullest GPU against the number of microbatches in a step, for fill and drain, for 1F1B, and for the whole model on one GPU. Fill and drain rises with every added microbatch, to 29.8 GB at 32. 1F1B stops rising once the step has as many microbatches as stages, and holds 4.5 GB at 32.</sub>

Under fill and drain a stage holds every microbatch of the step, so a larger batch
costs memory on every GPU. The one-GPU run peaks at 8.4 GB at
32 microbatches, and that figure is the one to hold the fill and drain peak
against: a schedule that holds every microbatch can use up the memory the cut was
meant to save.

## Where it fits

Pipeline parallelism is for a model that is too deep for one GPU, and it has three
costs that the runs above show or imply.

- **The bubble:** some GPU time is always idle. Keeping it small takes several times
  more microbatches than stages, so the batch has to be large enough to cut that way.
- **Uneven memory:** under 1F1B the first stage holds the most microbatches, and the
  first and last stages also carry the embedding and the head.
- **A chain is required:** the model has to be a sequence of layers that can be cut.
  The cut does not help when a single layer is too large for a GPU.

In return, the stages exchange little. One activation and one gradient per microbatch
cross each cut, and only between neighbours. No operation involves every GPU at once.
That makes the technique tolerant of slow links, so it is a common choice for the
connection between machines, with techniques that communicate more kept inside a
machine. How it behaves over a slower network than the direct links of this machine
is not measured here.

## The same pipeline in DeepSpeed

[`02_pipeline_parallelism_with_deepspeed.ipynb`](02_pipeline_parallelism_with_deepspeed.ipynb)
trains a GPT of 48 blocks and 1.46 billion weights as a DeepSpeed pipeline.
DeepSpeed cuts the list of layers into stages, places one stage on each GPU, and runs
the schedule and the messages itself.

Two things change against an ordinary training script.

**The model becomes a `PipelineModule`:** DeepSpeed receives the model as a list of
layers, a loss function and a number of stages. It cuts the list into that many
consecutive pieces, and each rank builds only its own piece. The argument
`partition_method="parameters"` asks for cuts that give every stage about the same
number of weights. Each layer in the list takes the output of the layer before it, so
a cut can fall between any two.

**The loop becomes one call:** an ordinary loop calls the forward pass, the backward
pass and the optimizer in turn. A pipeline cannot be driven that way, because a stage
does a forward pass of one microbatch and a backward pass of another in an order the
schedule decides. So the engine offers a single call, `train_batch`. It takes every
microbatch of one step from the data, runs the schedule on all stages with the
messages between them, updates the weights and returns the loss.

The config file has no setting called microbatches. Two lines give it together:

- `train_batch_size` is the number of sequences in one step.
- `train_micro_batch_size_per_gpu` is the number of sequences in one microbatch.

Their ratio is the number of microbatches in a step. With a batch of 32 and a
microbatch of 2, a step has 16 microbatches. DeepSpeed calls that ratio the gradient
accumulation steps, because the gradients of the microbatches add up before one
update.

The scripts are in `src/deepspeed/`. The first command is the baseline: the same
script, config and engine on one rank, which gives a pipeline of one stage. The
second cuts the model into 4 stages. The config files `pp_m4`, `pp_m8`, `pp_m16`
and `pp_m32` differ only in the batch size, and so in the number of microbatches.

```bash
cd 09-pipeline-parallelism/src/deepspeed
uv run python -m torch.distributed.run --nproc_per_node 1 train.py --deepspeed_config configs/pp_m16.json
uv run python -m torch.distributed.run --nproc_per_node 4 train.py --deepspeed_config configs/pp_m16.json
uv run python -m torch.distributed.run --nproc_per_node 4 train.py --deepspeed_config configs/pp_m32.json
```

The table compares the two runs with 16 microbatches, and
Figure 9 plots their memory.

| run | peak GB per GPU | ms a step | tokens per second |
|---|---|---|---|
| one GPU, one stage | 33.1 | 2035 | 16,103 |
| 4 GPUs, 4 stages | 9.7, 9.3, 8.3, 8.4 | 604 | 54,286 |

![Peak memory per GPU with DeepSpeed](../assets/results/09-pipeline-parallelism/02_pipeline_parallelism_with_deepspeed-1.png)

<sub><b>Figure 9.</b> Peak memory per GPU for the whole model on one GPU and for each of 4 stages, with 16 microbatches a step. The one GPU peaks at 33.1 GB, and the fullest stage at 9.7 GB.</sub>

The fullest stage holds 29% of the one-GPU peak,
and the pipeline runs at 3.37x the one-GPU throughput, where the formula
allows 3.37x. The next table follows the four config files.
Its speedups are measured against the one baseline run, on the assumption that one
GPU, which has no bubble, gives the same tokens per second however the batch is cut.
Figure 10 plots the throughput.

| microbatches | bubble | ms a step | tokens per second | speedup over one GPU | speedup, formula | peak GB, fullest GPU |
|---|---|---|---|---|---|---|
| 4 | 43% | 250 | 32,768 | 2.03x | 2.29x | 9.3 |
| 8 | 27% | 372 | 44,046 | 2.74x | 2.91x | 9.7 |
| 16 | 16% | 604 | 54,286 | 3.37x | 3.37x | 9.7 |
| 32 | 9% | 1077 | 60,833 | 3.78x | 3.66x | 9.7 |

![Throughput against microbatches with DeepSpeed](../assets/results/09-pipeline-parallelism/02_pipeline_parallelism_with_deepspeed-2.png)

<sub><b>Figure 10.</b> Throughput of 4 DeepSpeed stages against the number of microbatches in a step, with the one-GPU throughput as a flat line and the formula's prediction as a dashed line. The measured throughput rises with the microbatches and stays under the prediction, because a real step also spends time on messages and on the update.</sub>

## When to use pipeline parallelism

Pipeline parallelism solves one problem, a model too deep for one GPU, and pays for it
with the bubble. The table sets it against the other choices.

| Situation | What to use |
|---|---|
| The model fits on one GPU | Data parallelism. Every GPU works all the time, and no bubble is paid. |
| The model does not fit, and it is a chain of layers | Pipeline parallelism, with several times more microbatches than stages. |
| One layer alone is too large for a GPU | Tensor parallelism. A pipeline cuts between layers, not through one. |
| The model spans several machines | Pipeline parallelism between the machines, because only neighbouring stages exchange data. |
| The largest models, on many GPUs | A combination: a pipeline along the depth, with other techniques inside each stage. |

A pipeline can be combined with data parallelism in DeepSpeed without new code. When
the script starts with more ranks than `num_stages`, the extra ranks form more copies
of the pipeline, and each copy trains on its own data.

## By hand against DeepSpeed

A pipeline written by hand and the DeepSpeed pipeline do the same job. The table lists
who does each part of it.

| Part of the job | Written by hand | With DeepSpeed |
|---|---|---|
| Cutting the model | You choose which layers go to which stage | `partition_method`: balanced by weights, or by layer count |
| The schedule | You write the loop that orders the passes | Built in, alternating forward and backward passes |
| Messages between stages | You write every send and its matching receive | Inside `train_batch` |
| Number of microbatches | An argument of your own script | The ratio of two batch sizes in the config file |
| Mixed precision | You add it | One `fp16` entry in the config file |
| Recomputing activations to save memory | You add it | `activation_checkpoint_interval` |
| Pipeline and data parallelism together | You add it | Start more ranks than stages |

Writing the pipeline by hand shows where the bubble and the held activations come
from. For training, the library version is the one to use: it covers the same
mechanism and the parts around it.

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> A pipeline has 4 stages and a step has 16 microbatches. How many ticks does the forward half take, and what share of the time is a stage idle?</summary>

The forward half takes 16 + 4 - 1 = 19 ticks, and the backward half the same. A stage is busy for 16 of the 19, so it is idle for 3 / 19, about 16% of the time.

</details>

<details>
<summary><b>2.</b> Why does a stage have to keep the activations of a microbatch after its forward pass is done?</summary>

The backward pass of a layer needs what the layer saw in the forward pass. The stage keeps those activations until the gradient for that microbatch comes back from the stage after it, and frees them once its backward pass has run.

</details>

<details>
<summary><b>3.</b> A pipeline has 4 stages and a step has 32 microbatches. How many microbatches does each stage hold at most under fill and drain, and under 1F1B?</summary>

Under fill and drain every stage holds all 32, because no backward pass starts until every forward pass is done. Under 1F1B the stages hold 4, 3, 2 and 1.

</details>

<details>
<summary><b>4.</b> What crosses the cut between two stages in the forward pass, and what crosses it in the backward pass?</summary>

Forward, the activation the earlier stage produced. Backward, the gradient of the loss with respect to that activation, which has the same shape. No weight, weight gradient or optimizer state crosses. Each stage updates its own layers.

</details>

<details>
<summary><b>5.</b> The formula gives the speedup as `stages x m / (m + stages - 1)`. What does it give for one microbatch, and what does it approach for a large number of microbatches?</summary>

For one microbatch it gives 1: no gain over one GPU, because only one stage works at a time. As the microbatches grow it approaches the number of stages and never reaches it.

</details>

<details>
<summary><b>6.</b> Find the flaw: "The model is cut over four GPUs, so each GPU does a quarter of the work and the step takes a quarter of the time."</summary>

Each GPU does a quarter of the work, but not at the same moment. With one microbatch in the pipeline only one stage can work, and the step takes as long as on one GPU or a little longer. The time falls only when several microbatches are in flight, and then by less than a factor of four because of the bubble.

</details>

<details>
<summary><b>7.</b> Find the flaw: "1F1B is faster than fill and drain because it has a smaller bubble."</summary>

The two schedules have the same bubble and take the same time for a step. 1F1B runs backward passes earlier, so a stage frees activations earlier. What it saves is memory.

</details>

<details>
<summary><b>8.</b> A config file has `train_batch_size` 64 and `train_micro_batch_size_per_gpu` 4, and the script runs as one pipeline. How many microbatches does a step have?</summary>

64 / 4 = 16 microbatches. DeepSpeed calls this number the gradient accumulation steps.

</details>

<details>
<summary><b>9.</b> Find the flaw: "A pipeline on 4 GPUs ran 4.5 times faster than the same model on one GPU."</summary>

Four stages cannot give more than 4 times the throughput, and the bubble keeps the figure below 4. A number above 4 means the two runs differed in more than the stages: a different batch, precision, engine or data loader. A fair baseline is the same script on one rank.

</details>

<details>
<summary><b>10.</b> Find the flaw: "The model fits on one GPU, and there are four GPUs, so a pipeline of four stages is the best use of them."</summary>

A pipeline always pays the bubble, so four stages give less than four times the throughput. Data parallelism keeps every GPU busy for the whole step. A pipeline earns its place when the model does not fit on one GPU.

</details>

## What to remember

- Pipeline parallelism cuts a model into consecutive stages, one per GPU. One
  activation crosses each cut on the way forward and one gradient on the way back.
- With one microbatch in the pipeline the fullest GPU held
  2.6 GB against 8.4 GB on one GPU, and the
  step was no faster.
- With `m` microbatches in flight the idle share is `(stages - 1) / (m + stages - 1)`
  and the speedup is `stages x m / (m + stages - 1)`. At 32 microbatches on 4
  stages the measured speedup was 3.25x against 3.66x.
- Fill and drain and 1F1B take the same time and give the one-GPU gradients to within
  rounding. Fill and drain holds every microbatch on every stage, and 1F1B holds at
  most `stages - index`.
- DeepSpeed runs the same mechanism from a list of layers and one call to
  `train_batch`, and reached 3.37x on 4 stages with 16
  microbatches.

These results say how to use the technique. A pipeline buys memory and gives back part
of the speed as the bubble, so it suits a model that does not fit on one GPU and not
one that does. Use a schedule that alternates forward and backward passes, and a batch
large enough to cut into several times more microbatches than stages. A speedup is
only as good as its baseline: the same script on one rank. The runs here stayed inside
one machine, and the cost of the messages over a slower network is left open.
