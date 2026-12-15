# Distributed Training From Scratch

Training a 405B-parameter model takes about 6.5 TB of memory. An H100 has 80 GB.

Closing that gap is the whole subject. Every technique in this course exists to split a
model across hundreds of GPUs, keep all of them busy, and keep the network from eating
the time the extra GPUs were supposed to save. We build each one from scratch on real
hardware, measure what it costs, and only then read what PyTorch, DeepSpeed and Megatron
do in production.

![The path from one GPU to a cluster](assets/diagrams/learning-path.png)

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

## What you need

| | |
|---|---|
| Operating system | Linux, with a working NVIDIA driver |
| GPUs | One is enough for modules 00 to 02. Everything from module 03 on needs at least two |
| Written on | 8x A100-SXM4-80GB, all-to-all NVLink |
| Scaling | Nothing hardcodes a GPU count. Every notebook adapts to what it finds |
| Data | All synthetic and generated on the fly. No datasets, no model downloads |

The first notebook measures your own interconnect, so the numbers you compare against
later are yours and not the ones from this machine.

## What is in a module

```text
05-zero-and-fsdp/
    README.md                       the tutorial: the idea, the pictures, what was measured
    WALKTHROUGH.md                  one tiny model, worked by hand, number by number
    01_zero_from_scratch.ipynb      a notebook, committed with its outputs
    02_zero_with_deepspeed.ipynb
    03_fsdp.ipynb
    src/
        zero/                       the scripts notebook 01 runs
        deepspeed/                  the scripts and config files notebook 02 runs
        fsdp/
```

One more folder sits beside the modules. `coursekit/` is a small Python package that
`uv sync` installs. Every notebook's Setup cell imports the chart style and three
helpers from it, so none of that is repeated in a notebook.

**The README is the tutorial.** It explains the idea with pictures, walks through every
notebook, and shows the charts and numbers the notebooks produced on the reference
machine. You can read a whole module without running anything.

**The notebooks are the evidence.** They are committed with their outputs, so they can be
read as they are, and each one is self-contained. No notebook depends on another. Each
begins by restating the few ideas it leans on, so you can open any of them first.

**The code is in `src/`, as ordinary Python files.** A notebook does not hide code in
cells or write files behind your back. It prints a script with syntax colouring when you
ask to see it, and it runs the script with a plain command line. The same command works
in a terminal:

```bash
cd 05-zero-and-fsdp/src/zero
uv run python -m torch.distributed.run --nproc_per_node 2 zero1.py
```

## How it teaches

The course is written to be worked through, not read. It follows one rule from Socratic
tutoring: commit to an answer before you are shown one.

Every notebook has the same shape.

1. **The wall.** A concrete thing that breaks. A model that will not load, eight GPUs
   that deliver five GPUs of throughput.
2. **Before you start.** The handful of ideas the notebook assumes, each restated in a
   line or two.
3. **A skill map.** What you should be able to do by the end. Rate yourself from 0 to 5
   on each line before you begin, and again when you finish.
4. **The mechanism, built by hand.** A manual gradient hook before DDP, twenty lines of
   ZeRO before DeepSpeed, a column-parallel layer before PyTorch's own.
5. **Predict first.** Before each experiment, a question to answer on paper. Then the
   cell runs and you find out.
6. **The measurement.** Timings and memory on real GPUs. No claimed speedups, only
   measured ones, including the ones that turn out not to be speedups.
7. **Check yourself.** Questions with the answers folded away, including a few that ask
   you to find the flaw in a claim that sounds right.
8. **What to remember.** The few lines worth keeping.

Each module README ends the same way, with a set of questions across the whole module.

## The route

**One GPU and its limits**

| | Module | The wall you hit |
|---|---|---|
| 00 | Meet your cluster | You do not know how fast your GPUs can talk |
| 01 | The memory wall | A 7B model fails to load on an 80 GB card |
| 02 | Recompute and accumulate | Activations, not weights, eat your VRAM |

**Many GPUs talking**

| | Module | The wall you hit |
|---|---|---|
| 03 | Collectives | Eight GPUs must agree on one number |
| 04 | Data parallelism | Eight GPUs give you five times, not eight |

**Splitting the model**

| | Module | The wall you hit |
|---|---|---|
| 05 | ZeRO and FSDP | Every GPU holds an identical, redundant copy |
| 06 | Tensor parallelism | One layer does not fit on one GPU |
| 07 | Context parallelism | Attention is quadratic in sequence length |
| 08 | Pipeline parallelism | The model is deeper than one node |
| 09 | Mixture of experts | You want more parameters, not more FLOPs |

**Running it for real**

| | Module | The wall you hit |
|---|---|---|
| 10 | Putting it together | Five parallelism axes, one config to choose |
| 11 | Clusters and fault tolerance | A node dies at hour 300 of 400 |
| 12 | Profiling and benchmarking | You are at 30% MFU and cannot say why |

Start at `00-setup`.

## References

- [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook), Hugging Face
- [Distributed AI Systems](https://distaisys.com), Fuheng Wu (Packt)
- [Systems for Machine Learning](https://www.cse.iitb.ac.in/~mythili/sysml), Mythili Vutukuru and Saksham Rathi

API details and definitions follow the official documentation for
[PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html),
[FSDP](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html),
[PyTorch tensor parallelism](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html) and
[DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html).

## License

MIT
