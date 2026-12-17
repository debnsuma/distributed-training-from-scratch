<h1 align="center">Distributed Training From Scratch</h1>

<p align="center">
  <b>A hands-on course on how large language models are trained across many GPUs.</b><br>
  Each technique is written by hand, run on real hardware, and measured.
</p>

<p align="center">
  <a href="#what-this-course-is">What this is</a> |
  <a href="#the-five-ideas">The five ideas</a> |
  <a href="#how-two-real-models-were-trained">Real runs</a> |
  <a href="#what-is-covered">Modules</a> |
  <a href="#setup">Setup</a> |
  <a href="#how-to-work-through-a-module">How to study</a> |
  <a href="#words-you-will-meet">Glossary</a>
</p>

![The whole problem, in one picture](assets/sketches/sketch-problem.svg)

## What this course is

Large language models are too big for one GPU. Training one means spreading it over
many GPUs and getting them to cooperate. This course teaches how that is done, one
technique at a time.

It is written for self-study. You do not need a background in distributed systems. If
you can read Python and have seen a PyTorch training loop, you can start. Every term is
explained where it first appears, and there is a [glossary](#words-you-will-meet) at the
end of this page.

Each topic follows the same four steps:

1. **Start from a problem:** Something specific does not work: a model will not load,
   or eight GPUs fall well short of eight times the speed.
2. **Build the fix by hand**, on numbers small enough to check on paper.
3. **Run it on real GPUs** and measure what it saved and what it cost.
4. **Compare with the library version**, so you know what PyTorch or DeepSpeed is doing
   for you.

### On this page

- [Why this is hard](#why-this-is-hard)
- [The five ideas](#the-five-ideas), with a sketch of each
- [Choosing between them](#choosing-between-them)
- [What is covered](#what-is-covered), module by module, with links
- [Setup](#setup)
- [How to work through a module](#how-to-work-through-a-module)
- [Words you will meet](#words-you-will-meet)

## Why this is hard

Training keeps about 16 bytes of memory for every parameter of a model: the parameter
itself, its gradient, and three numbers the optimizer needs. DeepSeek-V3, one of the
largest openly released models, has 671 billion parameters, so by that count it needs
about 10.7 TB. One GPU has 80 GB.

![One model, 134 graphics cards of memory](assets/diagrams/course-gap.svg)

So the model has to be divided among many GPUs. That part is bookkeeping. The hard part
is that the GPUs then have to exchange data constantly, and the network between them is
far slower than the GPUs themselves. Every technique in this course is a different
answer to the same two questions: what do we divide, and how much talking does that
cost?

The modules build up in order.

![The path from one GPU to a cluster](assets/diagrams/learning-path.svg)

## The five ideas

There are five main ways to divide the work. Here is each one as a sketch.

### Data parallelism

![Data parallelism](assets/sketches/sketch-data-parallel.svg)

Put a full copy of the model on every GPU and give each one a different slice of the batch. Each GPU works out how the model should change based on its own slice, and then they average those results so that all the copies stay identical. This is the simplest method and the usual starting point. It does not reduce memory at all: its benefit is that more data is processed in each step.

Covered in [module 04](04-data-parallelism/README.md).

### ZeRO and FSDP

![ZeRO and FSDP](assets/sketches/sketch-zero.svg)

With data parallelism, eight GPUs hold eight identical copies of everything, which is wasteful. ZeRO has each GPU store only a part, and fetch the rest over the network when it is needed. It comes in three stages that share out more each time: first the optimizer state, then the gradients, then the weights themselves. FSDP is PyTorch's version of the third stage.

Covered in [module 05](05-zero-and-fsdp/README.md).

### Tensor parallelism

![Tensor parallelism](assets/sketches/sketch-tensor-parallel.svg)

Here the layers themselves are cut up. Each large weight matrix is divided into strips and every GPU holds one strip of every layer. All the GPUs work on the same input, each doing its part of each multiplication, and they add their partial results together. This is the method to use when a single layer is too large for one GPU, and it is also how very large models are served.

Covered in [module 06](06-tensor-parallelism/README.md).

### Sequence parallelism

![Sequence parallelism](assets/sketches/sketch-sequence-parallel.svg)

Tensor parallelism divides the large layers but leaves the small steps between them working on a full copy of the data on every GPU. Those small steps handle one token at a time, so between the large layers each GPU can keep just its own share of the tokens. It is an add-on to tensor parallelism that saves memory for almost no extra communication.

Covered in [module 07](07-sequence-parallelism/README.md).

### Context parallelism

![Context parallelism](assets/sketches/sketch-context-parallel.svg)

When the input is very long, the memory problem moves from the model to the input: attention needs a table with one entry for every pair of tokens. Context parallelism divides the input sequence among the GPUs. Since every token still has to be compared with every other token, the GPUs pass their pieces around a ring until each has seen them all.

Covered in [module 08](08-context-parallelism/README.md).

### All five side by side

A filled cell is something each GPU holds less of as you add GPUs.

![What each technique divides between the GPUs](assets/diagrams/course-map.svg)

| Technique | What each GPU stops holding in full | What it costs |
|---|---|---|
| **Data parallelism** | Nothing. You gain speed, not memory | One exchange per training step |
| **ZeRO and FSDP** | Optimizer state, then gradients, then the weights | More exchanges the more you share out |
| **Tensor parallelism** | A share of every layer and of the work inside it | An exchange inside every layer |
| **Sequence parallelism** | The intermediate results between the large layers | Almost nothing extra |
| **Context parallelism** | The intermediate results for most of a long input | One trip round the ring per layer |

## Choosing between them

Start at the top and follow the answers.

![Which idea do I need](assets/sketches/sketch-choose.svg)

### Reading the diagrams

The rendered diagrams and charts in every module use the same four colours. Amber
always means the network.

![How to read every picture in this course](assets/diagrams/course-legend.svg)

## How two real models were trained

No single idea is enough for a large model. Real training runs stack several, and which
ones they pick depends on the model and on the links between the GPUs. Two published
runs show this.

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

The pattern is the one the modules lead to. The techniques that talk the most stay on
the fast links inside a server, and the ones that talk the least reach across servers.
Modules 04 to 08 cover data parallelism, ZeRO, FSDP, tensor, sequence and context
parallelism. Pipeline and expert parallelism are [next on the route](#where-the-route-goes-next).

## What is covered

Modules 00 to 08 are complete: each has a tutorial page, notebooks that were run
and saved with their results, and the scripts they run.

[00 Meet your cluster](#00--meet-your-cluster) | [01 The memory wall](#01--the-memory-wall) | [02 Recompute and accumulate](#02--recompute-and-accumulate) | [03 Collectives](#03--collectives) | [04 Data parallelism](#04--data-parallelism) | [05 ZeRO and FSDP](#05--zero-and-fsdp) | [06 Tensor parallelism](#06--tensor-parallelism) | [07 Sequence parallelism](#07--sequence-parallelism) | [08 Context parallelism](#08--context-parallelism)

### 00  Meet your cluster

![Meet your cluster](assets/diagrams/interconnect.svg)

**The problem:** You do not know how fast your GPUs can talk to each other.

Before a road trip you check the car. Here you check the machine: how many GPUs, how they are wired together, and how fast data moves between them.

What you will build and measure:

- Count the GPUs and read how they are connected
- Time a copy from GPU to GPU, and from the host to a GPU
- Time the same matrix multiply in 32-bit and in 16-bit numbers

**Measured on the reference machine:** 8 GPUs found. One GPU sends to another at 272 GB/s, against 23 GB/s from the host's memory to a GPU.

Go to: [the tutorial](00-setup/README.md) | [notebook 1](00-setup/01_meet_your_cluster.ipynb)

### 01  The memory wall

![The memory wall](assets/diagrams/memory-wall.svg)

**The problem:** A model that looks small enough for the GPU still runs out of memory.

Training does not just store the model. For every number in the model it also keeps a gradient and the optimizer's notes, plus the scratch work of every layer.

What you will build and measure:

- Count the four things training keeps: weights, gradients, optimizer state, activations
- Work out the memory of an LLM from its shape, on paper
- Record the memory of a real training step and match it to the arithmetic

**Measured on the reference machine:** One training step of a 1.24B-parameter model peaks at 44.4 GB.

Go to: [the tutorial](01-the-memory-wall/README.md) | [notebook 1](01-the-memory-wall/01_memory_anatomy_of_an_llm.ipynb) | [notebook 2](01-the-memory-wall/02_measuring_memory_for_real.ipynb)

### 02  Recompute and accumulate

![Recompute and accumulate](assets/diagrams/grad-accumulation.svg)

**The problem:** The model fits. The scratch work of the layers does not.

Two trades. Throw scratch work away and redo it when needed, paying time for memory. Or feed the model small bites and add up the lessons before changing anything.

What you will build and measure:

- Activation recomputation, also called gradient checkpointing
- Gradient accumulation: a large batch from several small ones
- Measure what each one saves and what it costs

Go to: [the tutorial](02-recompute-and-accumulate/README.md) | [notebook 1](02-recompute-and-accumulate/01_activation_recomputation.ipynb)

### 03  Collectives

![Collectives](assets/diagrams/collectives-grid.svg)

**The problem:** Eight GPUs each hold a number, and all eight need the sum.

A collective is a group move, like a class passing papers along a row so that everybody ends up with the total. Every later technique is built from these moves.

What you will build and measure:

- The six operations: broadcast, scatter, gather, reduce, all-gather, reduce-scatter
- All-reduce, and the proof that it is a reduce-scatter followed by an all-gather
- The ring algorithm, and why its cost barely grows with the number of GPUs

Go to: [the tutorial](03-collectives/README.md) | [notebook 1](03-collectives/01_collectives_from_scratch.ipynb)

### 04  Data parallelism

![Data parallelism](assets/diagrams/wait-free.svg)

**The problem:** Eight GPUs do not give you eight times the speed.

Give every GPU a full copy of the model and a different slice of the data. After each step they average what they learned. Simple, and the network decides how well it scales.

What you will build and measure:

- Data parallelism by hand, the slow way and then with gradient hooks
- PyTorch's DistributedDataParallel, compared with the hand-written versions
- Scaling across model sizes, mixed precision and gradient accumulation
- A profiler trace that shows communication overlapping the backward pass

**Measured on the reference machine:** 8 GPUs ran the largest model 6.6x faster than one, not 8x. Sending gradients while the backward pass is still running cut a step from 43 ms to 36 ms.

Go to: [the tutorial](04-data-parallelism/README.md) | [notebook 1](04-data-parallelism/01_data_parallelism_from_scratch.ipynb) | [notebook 2](04-data-parallelism/02_data_parallelism_at_scale.ipynb) | [notebook 3](04-data-parallelism/03_watching_the_overlap.ipynb)

### 05  ZeRO and FSDP

![ZeRO and FSDP](assets/diagrams/zero-memory.svg)

**The problem:** Every GPU holds an identical copy of everything, and most of it is wasted.

Eight students each carry the whole textbook. ZeRO tears it into eight parts, one each, and they pass a chapter around only when somebody needs to read it.

What you will build and measure:

- ZeRO-1, ZeRO-2 and ZeRO-3 written from scratch on a 260-parameter model
- One training step followed number by number through all three stages
- DeepSpeed: one script, six config files, every stage measured, a model trained and saved
- FSDP, the same idea inside PyTorch

**Measured on the reference machine:** A 1.04B model on 8 GPUs peaks at 23.3, 6.3, 5.9, 5.2 GB per GPU under stages 0, 1, 2 and 3. Stage 3 takes 2.5x as long per step as stage 2.

Go to: [the tutorial](05-zero-and-fsdp/README.md) | [worked by hand](05-zero-and-fsdp/WALKTHROUGH.md) | [notebook 1](05-zero-and-fsdp/01_zero_from_scratch.ipynb) | [notebook 2](05-zero-and-fsdp/02_zero_with_deepspeed.ipynb) | [notebook 3](05-zero-and-fsdp/03_fsdp.ipynb)

### 06  Tensor parallelism

![Tensor parallelism](assets/diagrams/tp-split.svg)

**The problem:** The model itself is larger than one GPU, even for answering one question.

Cut every big table of numbers in the model into strips, one strip per GPU. Each GPU does its share of every multiplication and they add the shares together.

What you will build and measure:

- Cutting a matrix product by columns and by rows, on numbers you can check
- Column-parallel and row-parallel layers, and a whole transformer block
- Training a billion-parameter model at several degrees
- What one all-reduce costs, and why it cannot be hidden
- Serving a model too large for one GPU, and trading latency against throughput

**Measured on the reference machine:** Peak memory per GPU falls from 19.4 GB to 3.0 GB at TP=8, with the same loss. The shortest step is at TP=8, 1.4x shorter than one GPU.

Go to: [the tutorial](06-tensor-parallelism/README.md) | [worked by hand](06-tensor-parallelism/WALKTHROUGH.md) | [notebook 1](06-tensor-parallelism/01_tensor_parallelism_from_scratch.ipynb) | [notebook 2](06-tensor-parallelism/02_tensor_parallelism_for_inference.ipynb)

### 07  Sequence parallelism

![Sequence parallelism](assets/diagrams/sp-layouts.svg)

**The problem:** Tensor parallelism splits the big layers, and the small ones between them still keep a full copy on every GPU.

Between the big layers, each GPU only needs its own share of the words in the sentence. So hand out the words, and bring them back together only for the big layers.

What you will build and measure:

- Why layer norm, dropout and the residual stream are left whole by tensor parallelism
- Replacing one all-reduce with a reduce-scatter and an all-gather
- The shape of every tensor through a block, with and without it
- Memory and speed measured side by side

**Measured on the reference machine:** Activation memory in a training step falls by 15% on 2 GPUs and 48% on 8 GPUs, with the same loss and about the same step time.

Go to: [the tutorial](07-sequence-parallelism/README.md) | [worked by hand](07-sequence-parallelism/WALKTHROUGH.md) | [notebook 1](07-sequence-parallelism/01_sequence_parallelism_from_scratch.ipynb)

### 08  Context parallelism

![Context parallelism](assets/diagrams/cp-ring-steps.svg)

**The problem:** The input is as long as a book, and attention needs a table with a row and a column for every word.

Split the long text itself across GPUs. Every word still has to look at every other word, so the GPUs pass their pieces around a circle until each has seen them all.

What you will build and measure:

- Why attention memory grows with the square of the length
- Attention computed one block at a time with a running softmax
- Ring attention, checked equal to ordinary attention
- The causal mask, the uneven workload it causes, and the rebalanced split

**Measured on the reference machine:** For 65,536 tokens the score table needs 128 GB on one GPU and does not fit. On 8 GPUs, gathering every key peaks at 16.9 GB per GPU and the ring at 2.3 GB. Balancing the work cuts the ring from 190 ms to 118 ms.

Go to: [the tutorial](08-context-parallelism/README.md) | [worked by hand](08-context-parallelism/WALKTHROUGH.md) | [notebook 1](08-context-parallelism/01_context_parallelism_from_scratch.ipynb)


### Seeing it move

A few of the ideas are easier to follow as animations.

**Eight GPUs adding their numbers by passing them around a ring**

![Eight GPUs adding their numbers by passing them around a ring](assets/diagrams/ring-allreduce.gif)

**Gradients leaving for the network while the backward pass is still running**

![Gradients leaving for the network while the backward pass is still running](assets/diagrams/dp-overlap.gif)

**ZeRO-3 borrowing one layer's weights, using them, and giving them back**

![ZeRO-3 borrowing one layer's weights, using them, and giving them back](assets/diagrams/zero-3.gif)

**One tensor changing layout as it moves through a block under sequence parallelism**

![One tensor changing layout as it moves through a block under sequence parallelism](assets/diagrams/sp-flow.gif)

**Keys and values going round the ring while each GPU's answer builds up**

![Keys and values going round the ring while each GPU's answer builds up](assets/diagrams/cp-ring.gif)

## Setup

Everything runs through [uv](https://docs.astral.sh/uv/). Install it if the machine does
not have it already:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

It lands in `~/.local/bin`. If the shell still cannot find `uv`, open a new one or add
that directory to `PATH`.

```bash
git clone https://github.com/debnsuma/distributed-training-from-scratch.git
cd distributed-training-from-scratch
uv sync
uv run jupyter lab
```

That is the whole install. `uv sync` builds the environment from `uv.lock` and
`.python-version`, which together pin the interpreter and every package: CUDA-enabled
PyTorch, DeepSpeed and JupyterLab included. No conda, no pip, no manual CUDA wrangling,
and nothing is compiled or downloaded when a notebook runs.

### What you need

| | |
|---|---|
| Operating system | Linux, with a working NVIDIA driver |
| GPUs | One is enough for modules 00 to 02. Everything after that needs at least two |
| Written on | 8x A100-SXM4-80GB, all-to-all NVLink |
| Scaling | Nothing hardcodes a GPU count. Every notebook adapts to what it finds |
| Data | All synthetic and generated on the fly. No datasets, no model downloads |

You can also read the whole course without a GPU. Every notebook is saved with its
results, and every tutorial page shows the charts and numbers those runs produced.

## How to work through a module

![How to work through a module](assets/sketches/sketch-module.svg)

Every module folder has the same contents.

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

A good way to use them:

1. **Read the README first:** It explains the idea with pictures and shows what was
   measured. You can follow it without running anything.
2. **Check the walkthrough**, where there is one. It follows a model small enough that
   every number fits on the page, so you can verify each step with a calculator.
3. **Open a notebook:** Each one starts with a short "Before you start" section that
   restates what it assumes, so you can open any notebook without having done the
   others. Before each experiment there is a "Predict first" question. Write down your
   answer before you run the cell. Being wrong at this point is useful: it shows you
   exactly which part of the idea you had not yet understood.
4. **Look at the scripts in `src/`:** A notebook prints a script when it uses one and
   runs it with a plain command line. The same command works in a terminal, so you can
   change a number and run it again:

   ```bash
   cd 05-zero-and-fsdp/src/zero
   uv run python -m torch.distributed.run --nproc_per_node 2 zero1.py
   ```

5. **Answer the questions at the end:** Each notebook ends with "Check yourself" and
   each README with "Test yourself". The answers are folded away. A question you cannot
   answer points to the section worth reading again.

The skill map near the top of each notebook lists what you should be able to do
afterwards. Rate yourself on each line before you start and again when you finish.

`coursekit/`, beside the modules, is a small package that `uv sync` installs. Every
notebook imports the chart style and a few helpers from it.

## Words you will meet

| Word | What it means |
|---|---|
| **GPU** | A graphics card. It does the arithmetic of a neural network many times faster than a normal processor. |
| **VRAM** | The GPU's own memory. An A100 has 80 GB of it, and everything a GPU works on has to fit there. |
| **Parameter, or weight** | One of the numbers a model learns. A large language model has billions. |
| **Token** | A piece of text, about a word or part of a word. A model reads and writes tokens. |
| **Sequence, or context** | The run of tokens the model looks at in one go. |
| **Hidden size** | How many numbers the model uses to describe one token as it thinks about it. |
| **Batch** | The examples a model looks at before it updates itself once. |
| **Forward pass** | Running the model on a batch to get its answer. |
| **Loss** | One number that says how wrong the answer was. |
| **Backward pass** | Working out, for every weight, which way to nudge it to make the loss smaller. |
| **Gradient** | The result of the backward pass: one nudge direction for every weight. |
| **Optimizer** | The rule that turns gradients into new weights. Adam is the common one, and it keeps notes of its own for every weight. |
| **Activation** | The scratch work of a layer during the forward pass, kept because the backward pass needs it. |
| **Rank** | One process in a distributed job. Usually one rank drives one GPU. |
| **Collective** | An operation every rank takes part in at once, such as adding up a number that each holds. |
| **All-reduce** | The collective that leaves every rank holding the sum of what all of them had. |
| **Shard** | One GPU's piece of something that has been cut up. |
| **NVLink** | A fast direct cable between GPUs in the same machine. |
| **bf16** | Numbers stored in 16 bits in place of 32. Half the memory, and usually accurate enough. |

## Where the route goes next

These modules are not written yet. They are the topics that follow module 08.

| Next | The problem it addresses |
|---|---|
| Pipeline parallelism | The model is deeper than one machine can hold, so different layers live on different machines. |
| Mixture of experts | You want more parameters without more arithmetic per token. |
| Putting it together | Five ways to split a job, and one configuration to choose. |
| Clusters and fault tolerance | A machine dies at hour 300 of 400. |
| Profiling and benchmarking | The GPUs are busy a third of the time and you cannot say why. |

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

The two training runs in the table above are described in
[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) and
[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783).

## License

MIT
