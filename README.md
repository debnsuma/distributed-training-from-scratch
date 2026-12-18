<h1 align="center">Distributed Training From Scratch</h1>

<p align="center">
  A hands-on course on how large language models are trained across many GPUs.<br>
  Each technique is written by hand, run on real hardware, and measured.
</p>

<p align="center">
  <a href="#what-the-course-teaches">What it teaches</a> |
  <a href="#the-seven-ideas">The seven ideas</a> |
  <a href="#two-real-training-runs">Real runs</a> |
  <a href="#what-is-covered">Modules</a> |
  <a href="#setup">Setup</a> |
  <a href="#how-to-work-through-a-module">How to study</a> |
  <a href="#words-you-will-meet">Glossary</a>
</p>

## What the course teaches

This course teaches how a large language model is trained across many GPUs. It covers
seven ways to divide the work, and each one is written by hand, run on a machine with
8 A100 GPUs, and measured. After the course you can work out where the memory of a
training step goes, choose the technique that removes a given limit, and say what that
technique costs in communication. Figure 1 shows the problem all seven techniques
address.

![The whole problem in one picture](assets/sketches/sketch-problem.svg)

<sub><b>Figure 1.</b> The problem this course addresses. Training one large model needs about 10.7 TB of memory and one GPU holds 80 GB, so the model is cut into pieces, one per GPU. The GPUs then have to exchange data over the network (amber), and that exchange is the cost every technique tries to keep small.</sub>

The course is written for self-study. No background in distributed systems is needed.
A reader who can read Python and has seen a PyTorch training loop can start. Every term
is explained where it first appears, and a [glossary](#words-you-will-meet) closes this
page.

Each topic follows the same four steps:

1. **Start from a problem:** something specific does not work, such as a model that does
   not load, or eight GPUs that fall well short of eight times the speed.
2. **Build the fix by hand:** the numbers are small enough to check on paper.
3. **Run it on real GPUs:** the run measures what the fix saves and what it costs.
4. **Compare with the library version:** the comparison shows what PyTorch or DeepSpeed
   does for you.

**On this page:** [Why this is hard](#why-this-is-hard) |
[The seven ideas](#the-seven-ideas) |
[Choosing between them](#choosing-between-them) |
[Two real training runs](#two-real-training-runs) |
[What is covered](#what-is-covered) |
[Setup](#setup) |
[How to work through a module](#how-to-work-through-a-module) |
[Words you will meet](#words-you-will-meet)

## Why this is hard

A large model needs far more memory to train than one GPU holds. Training keeps about
16 bytes for every parameter of a model: the parameter itself, its gradient, and three
numbers the optimizer needs. DeepSeek-V3, one of the largest openly released models, has
671 billion parameters, so by that count it needs about 10.7 TB. One A100 GPU holds
80 GB. Figure 2 draws the two amounts to the same scale.

![Memory to train a 671-billion-parameter model against one GPU](assets/diagrams/course-gap.svg)

<sub><b>Figure 2.</b> Memory needed to train a 671-billion-parameter model (top bar, about 10.7 TB) against the memory of one GPU (amber bar, 80 GB), at the same scale. About 134 GPUs are needed for the memory alone, before any activation is stored.</sub>

The model therefore has to be divided among many GPUs. Dividing it is bookkeeping. The
hard part comes afterwards: the GPUs have to exchange data constantly, and the network
between them is far slower than the GPUs themselves. Every technique in this course
answers the same two questions in a different way. The first is what to divide. The
second is how much communication that division costs.

The modules build up in order, as Figure 3 shows. Each stage needs only what the
stage before it built.

![The path from one GPU to a cluster](assets/diagrams/learning-path.svg)

<sub><b>Figure 3.</b> The order of the modules, in four stages from left to right: one GPU and its limits, many GPUs that communicate, splitting the model, and running at scale. Modules 00 to 10 are written, and the later ones are planned.</sub>

## The seven ideas

There are seven main ways to divide the work, and this section sketches each one. All
pictures in the course use the same four colours, listed in Figure 4. Amber always
means the network.

![The four colours used in every picture](assets/diagrams/course-legend.svg)

<sub><b>Figure 4.</b> The four colours used in every picture of the course. White is the forward pass or something a GPU holds whole. Dark blue is the backward pass or the slice one GPU holds. Light blue is the optimizer update or a finished result. Amber is the network, any time GPUs exchange data.</sub>

### Data parallelism

Data parallelism puts a full copy of the model on every GPU and gives each one a different slice of the batch, as Figure 5 shows. Each GPU computes gradients from its own slice. The GPUs then average those gradients, so all the copies stay identical. This is the usual starting point. It saves no memory: the gain is that each step processes more data. It is covered in [module 04](04-data-parallelism/README.md).

![Data parallelism](assets/sketches/sketch-data-parallel.svg)

<sub><b>Figure 5.</b> Data parallelism on three GPUs. Every GPU holds the whole model and its own slice of the batch, and the amber arrows are the exchange that averages the gradients. No GPU holds less than before, so the gain is more data per step.</sub>

### ZeRO and FSDP

With data parallelism, eight GPUs hold eight identical copies of the weights, the gradients and the optimizer state. The Zero Redundancy Optimizer (ZeRO) has each GPU store one part and fetch the rest over the network when it is needed, as Figure 6 shows. ZeRO-1 shares out the optimizer state, ZeRO-2 adds the gradients, and ZeRO-3 adds the weights. Fully Sharded Data Parallel (FSDP) is the PyTorch version of ZeRO-3. It is covered in [module 05](05-zero-and-fsdp/README.md).

![ZeRO and FSDP](assets/sketches/sketch-zero.svg)

<sub><b>Figure 6.</b> ZeRO on three GPUs. Before, every GPU keeps all the weights, gradients and optimizer state. After, each GPU keeps one part (blue) and borrows one layer at a time over the network (amber), so memory per GPU falls and communication rises.</sub>

### Tensor parallelism

Tensor parallelism cuts the layers themselves. Each large weight matrix is divided into strips, and every GPU holds one strip of every layer, as Figure 7 shows. All the GPUs work on the same input. Each does its part of each multiplication, and the GPUs add their partial results together. Use it when a single layer is too large for one GPU. The largest models are also served this way. It is covered in [module 06](06-tensor-parallelism/README.md).

![Tensor parallelism](assets/sketches/sketch-tensor-parallel.svg)

<sub><b>Figure 7.</b> Tensor parallelism on three GPUs. One weight matrix is cut into three strips, one per GPU, and the amber arrows carry the partial results to be added. The sum is needed inside every layer, so this technique communicates the most.</sub>

### Sequence parallelism

Sequence parallelism is an addition to tensor parallelism. Tensor parallelism divides the large layers and leaves the small steps between them working on a full copy of the activations on every GPU. Those small steps handle one token at a time. Between the large layers each GPU can therefore keep only its own share of the tokens, as Figure 8 shows. The saving in memory costs almost no extra communication. It is covered in [module 07](07-sequence-parallelism/README.md).

![Sequence parallelism](assets/sketches/sketch-sequence-parallel.svg)

<sub><b>Figure 8.</b> One GPU during one transformer block under sequence parallelism. In the small steps (light blue) the GPU holds only its own tokens. Before a large layer (dark blue) it gathers all tokens, and afterwards it adds the results and keeps its share. The two amber exchanges together cost what the single exchange of tensor parallelism costs.</sub>

### Context parallelism

When the input is long enough, the memory problem moves from the model to the input. Attention needs a table with one entry for every pair of tokens. Context parallelism divides the input sequence among the GPUs, as Figure 9 shows. Every token still has to be compared with every other token, so the GPUs pass their pieces around a ring until each has seen them all. It is covered in [module 08](08-context-parallelism/README.md).

![Context parallelism](assets/sketches/sketch-context-parallel.svg)

<sub><b>Figure 9.</b> Context parallelism on four GPUs. The long sequence is cut into four parts, one per GPU. Each GPU keeps its own queries, and the keys and values travel round the ring (amber) until every query has met every key.</sub>

### Pipeline parallelism

Pipeline parallelism cuts the model by depth. The first GPU holds the first layers, the next GPU the layers after them, and so on, as Figure 10 shows. A batch is cut into microbatches that follow one another through the GPUs, so that several GPUs are busy at the same time. Only neighbouring GPUs exchange data, which makes this the technique that reaches furthest across machines. It is covered in [module 09](09-pipeline-parallelism/README.md).

![Pipeline parallelism](assets/sketches/sketch-pipeline-parallel.svg)

<sub><b>Figure 10.</b> Pipeline parallelism on four GPUs. Each GPU holds a run of consecutive layers. Activations pass to the next GPU on the forward pass and gradients come back on the backward pass (amber). Several microbatches are inside the pipeline at once.</sub>

### Expert parallelism

A mixture of experts replaces the one feed-forward network of a layer with several, called experts, and a router sends each token to a few of them. The model gains weights and a token still passes through only a few. Expert parallelism puts the experts on different GPUs, as Figure 11 shows, so a token travels to the GPU of its expert and its answer travels back. It is covered in [module 10](10-expert-parallelism/README.md).

![Expert parallelism](assets/sketches/sketch-expert-parallel.svg)

<sub><b>Figure 11.</b> Expert parallelism on three GPUs. Every GPU holds its own tokens, a copy of the router and some of the experts. A token whose expert lives on another GPU is sent there and its answer is sent back (amber), in an exchange where every GPU sends to every other GPU.</sub>

### All seven side by side

The seven ideas differ in what they divide. Figure 12 marks, for each technique, which
kinds of memory shrink on each GPU as GPUs are added. The table after it adds what each
technique costs in communication.

![What each technique divides between the GPUs](assets/diagrams/course-map.svg)

<sub><b>Figure 12.</b> What each technique divides between N GPUs. Rows are techniques and columns are the kinds of memory. A filled cell marked 1/N shrinks as GPUs are added, and a white cell stays whole on every GPU. Data parallelism divides nothing. Tensor parallelism with sequence parallelism divides every column by width, and pipeline parallelism divides every column by depth. Expert parallelism divides only the experts.</sub>

| Technique | What each GPU stops holding in full | What it costs |
|---|---|---|
| Data parallelism | Nothing. The gain is speed, not memory | One exchange per training step |
| ZeRO and FSDP | Optimizer state, then gradients, then the weights | More exchanges the more is shared out |
| Tensor parallelism | A share of every layer and of the work inside it | An exchange inside every layer |
| Sequence parallelism | The activations between the large layers | Almost nothing extra |
| Context parallelism | The activations for most of a long input | One trip round the ring per layer |
| Pipeline parallelism | Every layer it does not hold, with all that belongs to them | One activation and one gradient per microbatch, between neighbours only |
| Expert parallelism | The experts that live on other GPUs | Two all-to-all exchanges in every layer |

## Choosing between them

The choice depends on what does not fit on one GPU. Figure 13 turns that into four
questions. Start at the top left and follow the answers. If everything fits, data
parallelism is enough. If only the weights fit, ZeRO-1 or ZeRO-2 shares out the rest.
If the weights do not fit, the choice is between tensor parallelism, which needs the
fast links inside one machine, and ZeRO-3 or FSDP. Two ideas sit outside the chart.
Pipeline parallelism is added when the model has to reach across machines, because only
neighbouring GPUs exchange data. Expert parallelism applies only to a model built as a
mixture of experts.

![Which idea to use](assets/sketches/sketch-choose.svg)

<sub><b>Figure 13.</b> A decision chart for the first five ideas. White boxes are questions and blue boxes are answers. The questions ask, in order, whether everything fits on one GPU, whether the weights alone fit, whether the GPUs are connected inside one machine, and whether the input is very long. Context parallelism (amber) is added on top of the other choices when the input is long.</sub>

## Two real training runs

No single idea is enough for a large model. Real training runs combine several, and the
combination depends on the model and on the links between the GPUs. The table below
compares two published runs. Read it row by row to see which techniques each run uses
and how far each technique is spread.

|  | DeepSeek-V3 | Llama 3.1 405B |
|---|---|---|
| Kind of model | mixture of experts, 671 billion parameters, about 37 billion used per token | dense, 405 billion parameters, every one used for every token |
| Cluster | 2,048 H800 GPUs | up to 16,384 H100 GPUs |
| Inside one server | 8 GPUs joined by NVLink | 8 GPUs joined by NVLink |
| Tensor parallelism | none, to avoid its constant all-reduces | 8-way, kept inside one server |
| Context parallelism | not used | 16-way, for the long-context stage |
| Pipeline parallelism | 16-way | 16-way |
| Expert parallelism | 64-way, across 8 servers | does not apply |
| Data parallelism | with ZeRO-1 | fully sharded, as in FSDP |

Both runs follow the pattern the modules lead to. The techniques that communicate the
most stay on the fast links inside a server, and the ones that communicate the least
reach across servers. Modules 04 to 10 cover every technique in the table.

## What is covered

Modules 00 to 10 are complete. Each has a tutorial page, notebooks saved with their
results, and the scripts the notebooks run. Each entry below states the problem the
module starts from, the idea in plain words, what you build, and a result measured on
the reference machine (8 A100 GPUs joined by NVLink) where the module has one.

[00 Meet your cluster](#00--meet-your-cluster) | [01 The memory wall](#01--the-memory-wall) | [02 Recompute and accumulate](#02--recompute-and-accumulate) | [03 Collectives](#03--collectives) | [04 Data parallelism](#04--data-parallelism) | [05 ZeRO and FSDP](#05--zero-and-fsdp) | [06 Tensor parallelism](#06--tensor-parallelism) | [07 Sequence parallelism](#07--sequence-parallelism) | [08 Context parallelism](#08--context-parallelism) | [09 Pipeline parallelism](#09--pipeline-parallelism) | [10 Expert parallelism](#10--expert-parallelism)

### 00  Meet your cluster

**The problem:** You do not know how fast your GPUs can exchange data.

Before a road trip you check the car. Here you check the machine: how many GPUs it has, how they are connected, and how fast data moves between them. Figure 14 compares the links this course relies on.

![Meet your cluster](assets/diagrams/interconnect.svg)

<sub><b>Figure 14.</b> Transfer speed of three links, with bars drawn to scale: NVLink between GPUs in one machine, PCIe between a GPU and the host, and InfiniBand between machines. NVLink (amber) is many times faster than the other two, so the techniques that communicate most stay inside one machine.</sub>

What you build and measure:

- Count the GPUs and read how they are connected
- Time a copy from GPU to GPU, and from the host to a GPU
- Time the same matrix multiply in 32-bit and in 16-bit numbers

**Measured on the reference machine:** 8 GPUs found. One GPU sends to another at 274 GB/s, against 23 GB/s from the host's memory to a GPU.

Go to: [the tutorial](00-setup/README.md) | [notebook 1](00-setup/01_meet_your_cluster.ipynb)

### 01  The memory wall

**The problem:** A model that looks small enough for the GPU still runs out of memory.

Training stores more than the model. For every weight it also keeps a gradient and the optimizer state, and every layer keeps its intermediate results, called activations. Figure 15 adds up that memory for one model.

![The memory wall](assets/diagrams/memory-wall.svg)

<sub><b>Figure 15.</b> Memory needed to train an 8-billion-parameter model before any activation is stored, at 16 bytes per parameter. The four segments are the bf16 weights, the gradients, the 32-bit copy of the weights and the two Adam values. The amber bracket marks the 80 GB of one A100 GPU, and the total passes it.</sub>

What you build and measure:

- Count the four things training keeps: weights, gradients, optimizer state and activations
- Work out the memory of a large language model from its shape, on paper
- Record the memory of a real training step and match it to the arithmetic

**Measured on the reference machine:** One training step of a 1.24B-parameter model peaks at 44.4 GB.

Go to: [the tutorial](01-the-memory-wall/README.md) | [notebook 1](01-the-memory-wall/01_memory_anatomy_of_an_llm.ipynb) | [notebook 2](01-the-memory-wall/02_measuring_memory_for_real.ipynb)

### 02  Recompute and accumulate

**The problem:** The model fits. The activations of its layers do not.

Two trades save memory on one GPU. The first throws activations away and computes them again when needed. The second feeds the model small batches and adds up their gradients before one update. Figure 16 shows the second trade.

![Recompute and accumulate](assets/diagrams/grad-accumulation.svg)

<sub><b>Figure 16.</b> Gradient accumulation with four small batches. Each small batch (white) produces a gradient (dark blue) that is added to a running sum (light blue), and the optimizer updates the weights once at the end. Only the activations of one small batch are in memory at any moment.</sub>

What you build and measure:

- Activation recomputation, also called gradient checkpointing
- Gradient accumulation: a large batch from several small ones
- Measure what each one saves and what it costs

Go to: [the tutorial](02-recompute-and-accumulate/README.md) | [notebook 1](02-recompute-and-accumulate/01_activation_recomputation.ipynb)

### 03  Collectives

**The problem:** Eight GPUs each hold a number, and all eight need the sum.

A collective is a group operation, like a class passing papers along a row until everybody holds the total. Every later technique is built from these operations. Figure 17 shows six of them on four ranks.

![Collectives](assets/diagrams/collectives-grid.svg)

<sub><b>Figure 17.</b> Six collectives on four ranks. In each panel a row is the buffer of one rank, drawn before and after the operation, and an amber cell is a sum. All-reduce leaves the sum on every rank, and reduce-scatter leaves each rank with only its own slice of the sum.</sub>

What you build and measure:

- The six operations: broadcast, scatter, gather, reduce, all-gather, reduce-scatter
- All-reduce, and the proof that it is a reduce-scatter followed by an all-gather
- The ring algorithm, and why its cost grows little with the number of GPUs

Go to: [the tutorial](03-collectives/README.md) | [notebook 1](03-collectives/01_collectives_from_scratch.ipynb)

### 04  Data parallelism

**The problem:** Eight GPUs do not give eight times the speed.

Every GPU gets a full copy of the model and a different slice of the batch. After each step the GPUs average their gradients, so the network decides how well the method scales. Figure 18 shows when that exchange can happen.

![Data parallelism](assets/diagrams/wait-free.svg)

<sub><b>Figure 18.</b> Two timelines of one training step on a three-layer model. Top: one all-reduce (amber) starts after the whole backward pass (dark blue). Bottom: one all-reduce per layer starts as soon as the gradient of that layer exists, so the network works during the backward pass and the optimizer update (light blue) comes earlier.</sub>

What you build and measure:

- Data parallelism by hand, the slow way and then with gradient hooks
- PyTorch's DistributedDataParallel, compared with the hand-written versions
- Scaling across model sizes, mixed precision and gradient accumulation
- A profiler trace that shows communication overlapping the backward pass

**Measured on the reference machine:** 8 GPUs ran the largest model 6.5x faster than one GPU, not 8x. Sending gradients while the backward pass was still running cut a step from 44 ms to 35 ms.

Go to: [the tutorial](04-data-parallelism/README.md) | [notebook 1](04-data-parallelism/01_data_parallelism_from_scratch.ipynb) | [notebook 2](04-data-parallelism/02_data_parallelism_at_scale.ipynb) | [notebook 3](04-data-parallelism/03_watching_the_overlap.ipynb)

### 05  ZeRO and FSDP

**The problem:** Every GPU holds an identical copy of everything, and most of that memory is wasted.

Eight students each carry the whole textbook. ZeRO tears it into eight parts, one per student, and a chapter is passed around only when somebody needs to read it. Figure 19 shows what each GPU still holds afterwards.

![ZeRO and FSDP](assets/diagrams/zero-memory.svg)

<sub><b>Figure 19.</b> Weights, gradients and optimizer state held by each of 8 GPUs for an 8-billion-parameter model, drawn to scale. The amber line marks the 80 GB of one GPU. Without ZeRO the bar passes the line. ZeRO-1, ZeRO-2 and ZeRO-3 each shrink one more segment to an eighth.</sub>

What you build and measure:

- ZeRO-1, ZeRO-2 and ZeRO-3 written from scratch on a 260-parameter model
- One training step followed number by number through ZeRO-1, ZeRO-2 and ZeRO-3
- DeepSpeed: one script and six config files, with every setting measured and a model trained and saved
- Fully Sharded Data Parallel (FSDP), the same idea inside PyTorch

**Measured on the reference machine:** A 1.04B-parameter model on 8 GPUs peaks at 23.3, 6.3, 5.9, 5.2 GB per GPU with no sharing, then under ZeRO-1, ZeRO-2 and ZeRO-3. ZeRO-3 takes 2.6x as long per step as ZeRO-2.

Go to: [the tutorial](05-zero-and-fsdp/README.md) | [worked by hand](05-zero-and-fsdp/WALKTHROUGH.md) | [notebook 1](05-zero-and-fsdp/01_zero_from_scratch.ipynb) | [notebook 2](05-zero-and-fsdp/02_zero_with_deepspeed.ipynb) | [notebook 3](05-zero-and-fsdp/03_fsdp.ipynb)

### 06  Tensor parallelism

**The problem:** The model is larger than one GPU, even for answering one question.

Every large table of numbers in the model is cut into strips, one strip per GPU. Each GPU does its share of every multiplication, and the GPUs add their shares together. Figure 20 compares it with the two earlier techniques.

![Tensor parallelism](assets/diagrams/tp-split.svg)

<sub><b>Figure 20.</b> What one GPU holds under data parallelism, ZeRO-3 and tensor parallelism. A full bar is the whole item and a short bar is the share of one GPU. Tensor parallelism is the only row where the activations (amber) also shrink.</sub>

What you build and measure:

- Cutting a matrix product by columns and by rows, on numbers you can check
- Column-parallel and row-parallel layers, and a whole transformer block
- Training a billion-parameter model split across 1, 2, 4 and 8 GPUs
- What one all-reduce costs, and why it cannot be hidden
- Serving a model too large for one GPU, and trading latency against throughput

**Measured on the reference machine:** Peak memory per GPU falls from 19.4 GB to 3.0 GB when the model is split across 8 GPUs, with the same loss. The shortest step is on 4 GPUs, 1.5x shorter than on one GPU.

Go to: [the tutorial](06-tensor-parallelism/README.md) | [worked by hand](06-tensor-parallelism/WALKTHROUGH.md) | [notebook 1](06-tensor-parallelism/01_tensor_parallelism_from_scratch.ipynb) | [notebook 2](06-tensor-parallelism/02_tensor_parallelism_for_inference.ipynb)

### 07  Sequence parallelism

**The problem:** Tensor parallelism splits the large layers. The small steps between them still keep a full copy on every GPU.

Between the large layers, each GPU needs only its own share of the words in the sentence. The words are handed out there and brought back together only for the large layers. Figure 21 shows the two ways to share out the same activation.

![Sequence parallelism](assets/diagrams/sp-layouts.svg)

<sub><b>Figure 21.</b> One activation of 4 tokens (rows) by 8 hidden numbers (columns), shared between two GPUs (light and dark blue). Split by hidden size, each GPU holds half of every token, which the large layers need. Split by tokens, each GPU holds half the tokens in full, which is enough for layer norm, dropout and the residual addition.</sub>

What you build and measure:

- Why tensor parallelism leaves layer norm, dropout and the residual stream whole
- Replacing one all-reduce with a reduce-scatter and an all-gather
- The shape of every tensor through a block, with and without sequence parallelism
- Memory and speed measured side by side

**Measured on the reference machine:** Activation memory in a training step falls by 15% on 2 GPUs and 48% on 8 GPUs, with the same loss and about the same step time.

Go to: [the tutorial](07-sequence-parallelism/README.md) | [worked by hand](07-sequence-parallelism/WALKTHROUGH.md) | [notebook 1](07-sequence-parallelism/01_sequence_parallelism_from_scratch.ipynb)

### 08  Context parallelism

**The problem:** The input is as long as a book, and attention needs a table with a row and a column for every word.

The long text itself is split across the GPUs. Every word still has to look at every other word, so the GPUs pass their pieces around a ring until each has seen them all. Figure 22 follows the pieces round the ring.

![Context parallelism](assets/diagrams/cp-ring-steps.svg)

<sub><b>Figure 22.</b> Ring attention on four GPUs. Each row is one step, and each cell is the block of keys and values a GPU holds at that step. Amber blocks arrived from a neighbour. A pale block comes from further along the sequence and is masked out entirely, so with the tokens in order the last GPU does the most work.</sub>

What you build and measure:

- Why attention memory grows with the square of the length
- Attention computed one block at a time with a running softmax
- Ring attention, checked equal to ordinary attention
- The causal mask, the uneven workload it causes, and the rebalanced split

**Measured on the reference machine:** For 65,536 tokens the attention score table needs 128 GB on one GPU and does not fit. On 8 GPUs, gathering every key peaks at 16.9 GB per GPU and the ring at 2.3 GB. Balancing the work between the GPUs cuts the ring from 190 ms to 120 ms.

Go to: [the tutorial](08-context-parallelism/README.md) | [worked by hand](08-context-parallelism/WALKTHROUGH.md) | [notebook 1](08-context-parallelism/01_context_parallelism_from_scratch.ipynb)

### 09  Pipeline parallelism

**The problem:** The model has more layers than one GPU can hold.

The layers are dealt out in order, like stations on an assembly line. Each GPU does its layers and hands the result to the next one, and several batches are on the line at once so that no station stands idle for long. Figure 23 shows the cut.

![Pipeline parallelism](assets/diagrams/pp-stages.svg)

<sub><b>Figure 23.</b> A model of 24 blocks cut into four stages, one per GPU. Each GPU holds only its own run of layers. Between two neighbouring GPUs an activation travels right on the forward pass and a gradient travels back on the backward pass (amber).</sub>

What you build and measure:

- A model cut into stages, first with one microbatch travelling at a time
- The timetable of a pipeline, and the idle time called the bubble
- Two schedules written by hand: fill and drain, and one forward, one backward
- The same pipeline in DeepSpeed, and how the number of microbatches sets its speed

**Measured on the reference machine:** With 16 microbatches in flight, 4 GPUs in a pipeline process 3.0x the tokens per second of one GPU. The fullest GPU peaks at 15.5 GB when every forward pass runs first, and at 4.5 GB when forward and backward passes take turns.

Go to: [the tutorial](09-pipeline-parallelism/README.md) | [notebook 1](09-pipeline-parallelism/01_pipeline_parallelism_from_scratch.ipynb) | [notebook 2](09-pipeline-parallelism/02_pipeline_parallelism_with_deepspeed.ipynb)

### 10  Expert parallelism

**The problem:** A model needs more weights, and every token cannot afford to pass through all of them.

The model keeps several specialists, called experts, and a router sends each word to only a couple of them. The experts live on different GPUs, so a word travels to the GPU of its expert and the answer travels back. Figure 24 shows where everything lives.

![Expert parallelism](assets/diagrams/ep-layout.svg)

<sub><b>Figure 24.</b> Expert parallelism on two GPUs. Each GPU holds two of the four tokens, a copy of attention and of the router, and two of the four experts. The all-to-all exchange between them (amber) carries tokens to the experts they chose and brings the answers back.</sub>

What you build and measure:

- A mixture of experts written from scratch: a router, top-2 routing and a balance penalty
- A dense model and a mixture of experts trained on the same text and compared
- Experts spread over GPUs, with an all-to-all exchange that autograd can follow
- What an unbalanced router does to the busiest GPU

**Measured on the reference machine:** A layer with 16 experts needs 2.0 GB for the experts on one GPU and 0.25 GB per GPU on 8 GPUs. The layer takes 554 ms on one GPU and 70 ms on 8, with the same answer to within rounding.

Go to: [the tutorial](10-expert-parallelism/README.md) | [worked by hand](10-expert-parallelism/WALKTHROUGH.md) | [notebook 1](10-expert-parallelism/01_mixture_of_experts_from_scratch.ipynb) | [notebook 2](10-expert-parallelism/02_expert_parallelism_from_scratch.ipynb)


### Seeing it move

Some of the ideas are easier to follow as animations. Each animation below loops.

Figure 25 shows how eight GPUs add their numbers without any one GPU collecting everything.

![Ring all-reduce on eight GPUs](assets/diagrams/ring-allreduce.gif)

<sub><b>Figure 25.</b> Ring all-reduce on eight GPUs. Each GPU cuts its data into chunks and sends one chunk to its neighbour per step (amber). After one trip round the ring every chunk holds the full sum, and a second trip hands every sum to every GPU.</sub>

Figure 26 shows why data parallelism does not have to wait for the backward pass to finish before it communicates.

![Gradients sent during the backward pass](assets/diagrams/dp-overlap.gif)

<sub><b>Figure 26.</b> Data parallelism with overlap. The backward pass finishes the last layer first, and the gradient of each layer leaves for the network (amber) as soon as it exists. Communication and computation then run at the same time, and the step ends sooner.</sub>

Figure 27 follows one layer through ZeRO-3, where no GPU holds the full weights.

![ZeRO-3 borrowing the weights of one layer](assets/diagrams/zero-3.gif)

<sub><b>Figure 27.</b> ZeRO-3 on one layer. Each GPU stores only its own shard of the weights. Before the layer runs, the GPUs gather the full weights over the network (amber), use them, and free them again, so the full weights of only one layer are in memory at a time.</sub>

Figure 28 follows one tensor through a transformer block and shows where its layout changes.

![One tensor through a block under sequence parallelism](assets/diagrams/sp-flow.gif)

<sub><b>Figure 28.</b> Sequence parallelism through one transformer block. Between the large layers the tensor is split by tokens, and each GPU holds its own share. An all-gather (amber) rebuilds the full tensor for a large layer, and a reduce-scatter (amber) splits it again afterwards.</sub>

Figure 29 shows ring attention, the exchange at the centre of context parallelism.

![Keys and values going round the ring](assets/diagrams/cp-ring.gif)

<sub><b>Figure 29.</b> Ring attention. Each GPU keeps its own queries while the blocks of keys and values move one GPU along the ring per step (amber). The attention output of each GPU builds up step by step and is complete after one trip round the ring.</sub>

Figure 30 fills in the timetable of a four-GPU pipeline one tick at a time, under two schedules.

![Two pipeline timetables filling in](assets/diagrams/pp-timetable.gif)

<sub><b>Figure 30.</b> A pipeline of four GPUs working through eight microbatches. White cells are forward passes, dark blue cells are backward passes and grey cells are idle time. The upper timetable runs every forward pass first. The lower one starts the backward passes early, so each GPU holds only a few microbatches at once, and both finish at the same tick.</sub>

## Setup

The course needs a Linux machine with NVIDIA GPUs and one tool,
[uv](https://docs.astral.sh/uv/), which installs everything else. The course can also be
read without a GPU. Every notebook is saved with its results, and every tutorial page
shows the charts and numbers those runs produced.

### What you need

The table lists the requirements for running the notebooks yourself.

| Item | Requirement |
|---|---|
| Operating system | Linux, with a working NVIDIA driver |
| GPUs | One is enough for modules 00 to 02. Every later module needs at least two |
| Reference machine | 8x A100-SXM4-80GB, all-to-all NVLink |
| Scaling | Nothing hardcodes a GPU count. Every notebook adapts to what it finds |
| Data | All synthetic and generated on the fly. No datasets, no model downloads |

### Install

Install uv if the machine does not have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

The installer puts uv in `~/.local/bin`. If the shell still cannot find `uv`, open a new
shell or add that directory to `PATH`. Then clone the course and start JupyterLab:

```bash
git clone https://github.com/debnsuma/distributed-training-from-scratch.git
cd distributed-training-from-scratch
uv sync
uv run jupyter lab
```

These four commands are the whole install. `uv sync` builds the environment from
`uv.lock` and `.python-version`. Together the two files pin the interpreter and every
package, including CUDA-enabled PyTorch, DeepSpeed and JupyterLab. No conda, no pip and
no manual CUDA setup is needed, and nothing is compiled or downloaded when a notebook
runs.

## How to work through a module

Every module is studied in the same five steps, shown in Figure 31: read the
tutorial, check the worked example, run a notebook, change the scripts, and answer the
questions.

![How to work through a module](assets/sketches/sketch-module.svg)

<sub><b>Figure 31.</b> The five steps for studying one module, from left to right. Read the idea in the README, check a small example by hand in the walkthrough, predict and then run the notebook, change the scripts in `src/`, and test yourself on the questions.</sub>

Every module folder has the same contents:

```text
05-zero-and-fsdp/
    README.md                       the tutorial: the idea, the pictures, what was measured
    WALKTHROUGH.md                  one tiny model, worked by hand, number by number
    01_zero_from_scratch.ipynb      a notebook, saved with its results
    02_zero_with_deepspeed.ipynb
    03_fsdp.ipynb
    src/
        zero/                       the scripts notebook 01 runs
        deepspeed/                  the scripts and config files notebook 02 runs
        fsdp/
```

The five steps use those files in order:

1. **Read the README first:** it explains the idea with pictures and shows what was
   measured. You can follow it without running anything.
2. **Check the walkthrough, where there is one:** it follows a model small enough that
   every number fits on the page, so you can verify each step with a calculator.
3. **Open a notebook:** each one starts with a short "Before you start" section that
   restates what it assumes, so you can open any notebook without the others. Before
   each experiment there is a "Predict first" question. Write down your answer before
   you run the cell. A wrong prediction is useful, because it shows which part of the
   idea you have not yet understood.
4. **Look at the scripts in `src/`:** a notebook prints a script when it uses one and
   runs it with a plain command line. The same command works in a terminal, so you can
   change a number and run it again:

   ```bash
   cd 05-zero-and-fsdp/src/zero
   uv run python -m torch.distributed.run --nproc_per_node 2 zero1.py
   ```

5. **Answer the questions at the end:** each notebook ends with "Check yourself" and
   each README with "Test yourself". The answers are folded away. A question you cannot
   answer points to the section worth reading again.

Two more things help. The skill map near the top of each notebook lists what you should
be able to do afterwards. Rate yourself on each line before you start and again when you
finish. `coursekit/`, beside the modules, is a small package that `uv sync` installs,
and every notebook imports the chart style and a few helpers from it.

## Words you will meet

The table defines the terms the modules use most. Each module also defines its own
terms where they first appear.

| Word | What it means |
|---|---|
| **GPU** | Graphics processing unit. It does the arithmetic of a neural network many times faster than a normal processor. |
| **VRAM** | The memory of a GPU. An A100 has 80 GB, and everything the GPU works on has to fit there. |
| **Weight, or parameter** | One of the numbers a model learns. A large language model has billions. |
| **Token** | A piece of text, about a word or part of a word. A model reads and writes tokens. |
| **Sequence, or context** | The run of tokens the model reads at once. |
| **Hidden size** | How many numbers the model uses to describe one token. |
| **Batch** | The examples a model reads before it updates its weights once. |
| **Step** | One update of the weights: a forward pass, a backward pass and an optimizer update. |
| **Forward pass** | Running the model on a batch to get its answer. |
| **Loss** | One number that says how wrong the answer is. |
| **Backward pass** | Working out, for every weight, which way to change it to make the loss smaller. |
| **Gradient** | The result of the backward pass: one direction of change for every weight. |
| **Optimizer** | The rule that turns gradients into new weights. Adam is the common one. |
| **Optimizer state** | The extra numbers the optimizer keeps for every weight from one step to the next. |
| **Activation** | The intermediate result of a layer in the forward pass, kept because the backward pass needs it. |
| **Rank** | One process in a distributed job. Usually one rank drives one GPU. |
| **Collective** | An operation every rank takes part in at once, such as adding up a number that each holds. |
| **All-reduce** | The collective that leaves every rank holding the sum of what all of them had. |
| **Shard** | The piece one GPU holds of something that has been cut up. |
| **All-to-all** | The collective in which every rank sends a different piece to every other rank. |
| **Stage** | A run of neighbouring layers placed on one GPU in a pipeline. |
| **Microbatch** | A small part of a batch that travels through a pipeline on its own. |
| **Expert** | One of several feed-forward networks in a layer. A token passes through only a few of them. |
| **Router** | The small layer that chooses which experts a token visits. |
| **NVLink** | A fast direct connection between GPUs in the same machine. |
| **bf16** | A number format of 16 bits in place of 32. It halves the memory and is usually accurate enough. |

## Where the route goes next

These modules are not written yet. They are the topics that follow module 10, and
the table gives the problem each one starts from.

| Next | The problem it addresses |
|---|---|
| Putting it together | There are seven ways to split a job, and one configuration to choose. |
| Clusters and fault tolerance | A machine fails at hour 300 of a 400-hour run. |
| Profiling and benchmarking | The GPUs are busy a third of the time and the cause is unknown. |

## References

The course draws on three sources for its structure and its line of explanation.

- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook), Hugging Face
- [Distributed AI Systems](https://distaisys.com), Fuheng Wu (Packt)
- [Systems for Machine Learning](https://www.cse.iitb.ac.in/~mythili/sysml), Mythili Vutukuru and Saksham Rathi

API details and definitions follow the official documentation for
[PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html),
[FSDP](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html),
[PyTorch tensor parallelism](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html) and
[DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html).

The two training runs in the comparison table are described in
[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) and
[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783).

## License

MIT
