# Meet your cluster

![In plain words: Before a road trip you check the car. Here you check the machine: how many GPUs it has, how they are connected, and how fast data moves between them.](../assets/callouts/00-setup-plain-words.svg)

Every technique in this course moves data between graphics processing units (GPUs), so
the speed of the link between them decides which techniques pay off. This page measures
that speed, and the speed of computation, on the machine used for the course: 8
A100 GPUs joined by NVLink, a direct GPU to GPU link. On this machine the direct path
carries 274 GB/s, 12 times the rate of the path through the host.
Figure 1 compares the kinds of link a training job meets.

![Not every link runs at the same speed](../assets/diagrams/interconnect.svg)

<sub><b>Figure 1.</b> Bandwidth of three kinds of link, with bars drawn to scale: NVLink between GPUs in one node, PCI Express between a GPU and host memory, and InfiniBand between nodes. The direct link between GPUs is many times faster than the other two, so a technique that communicates often belongs on it.</sub>

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Read a topology matrix and name the GPU pairs that share a fast link |
| 2 | Measure GPU to GPU and GPU to host bandwidth with a timed copy |
| 3 | Measure the compute throughput of a GPU in fp32 and bf16 |
| 4 | Combine bandwidth and throughput into the ratio that decides whether communication can be hidden |

## Why measure first

Every technique in this course moves data between GPUs. Gradients are summed across
them, weights are gathered from them, and activations are handed from one to the next.
Each of those moves takes time, and the link sets how much.

The same code can run at different speeds on two machines with the same GPUs. Two GPUs
in one chassis can be joined by NVLink, which moves hundreds of gigabytes a second, or
only by PCI Express through the host, which moves a tenth of that. The code is
identical and the step time is not. The first thing to learn about a machine is
therefore the three numbers in the table below, each with the kind of technique it
limits.

| Number | What it limits |
|---|---|
| GPU to GPU bandwidth | Anything that gathers or scatters state between GPUs |
| GPU to host bandwidth | Anything that offloads state to CPU memory |
| Compute throughput | How much math is available to hide communication behind |

## The notebook

[`01_meet_your_cluster.ipynb`](01_meet_your_cluster.ipynb) measures all three numbers
in five steps.

1. **Hardware:** the notebook prints the GPU model, its memory and the library versions
   in the environment.
2. **Topology:** `nvidia-smi topo -m` prints the topology matrix, a table with one entry
   for each pair of GPUs. An entry like `NV12` means twelve bonded NVLink lanes join
   that pair. `PHB` or `SYS` means the path goes through the host.
3. **GPU to GPU copy:** a large tensor is copied between every pair of GPUs and timed.
   The topology matrix says what the link should do. The copy says what it does.
4. **Host copy:** the same copy runs to and from host memory, the slow path.
5. **Compute:** matrix multiplication (matmul) is timed in two number formats and set
   against the bandwidth. The formats are fp32, which uses 4 bytes per value, and bf16,
   which uses 2.

## What it measured here

The table lists the five measurements on this machine, 8x A100-SXM4-80GB. Compute
throughput is in TFLOP/s, trillions of floating-point operations per second.

| Path | Measured |
|---|---|
| GPU to GPU, over NVLink | 274 GB/s |
| Host to GPU | 23 GB/s |
| GPU to host | 9 GB/s |
| Matmul, fp32 | 19 TFLOP/s |
| Matmul, bf16 | 270 TFLOP/s |

The GPU to GPU path is 12 times faster than the path through the host.
That ratio is why moving a tensor to the CPU inside a training loop costs so much, and
why a technique that communicates constantly is kept on the fast link.

The second ratio sets compute against bandwidth. In the time it takes to send one
gigabyte to a neighbouring GPU, this machine can do about 984 TFLOP
of bf16 math. Communication is free only when there is that much computation to run
alongside it. A technique that sends data and has nothing to compute in the meantime
pays the full price in step time.

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> You receive a new machine with eight GPUs. Which three numbers do you measure before you plan a distributed training run, and what does each one limit?</summary>

GPU to GPU bandwidth limits anything that moves state between GPUs. GPU to host bandwidth limits anything that offloads state to CPU memory. Compute throughput sets how much math there is to run alongside communication.

</details>

<details>
<summary><b>2.</b> Two GPU pairs in one machine show `NV12` and `PHB` in the topology matrix. One technique communicates on every layer and another communicates once per step. Which technique goes on which pair?</summary>

The technique that communicates on every layer goes on the `NV12` pair, the direct link. The technique that communicates once per step can tolerate the slower path through the host bridge.

</details>

<details>
<summary><b>3.</b> A colleague quotes the specified bandwidth of the link. Why is that not enough?</summary>

A specification states what the link can do in ideal conditions. A timed copy includes driver overhead and contention, so it reports what your code gets.

</details>

<details>
<summary><b>4.</b> The measured bf16 matmul rate is many times the fp32 rate on this GPU. How does the compute-to-bandwidth ratio change when you switch to bf16?</summary>

The ratio rises. The GPU does far more math in the time one gigabyte is on the link, so the same amount of communication takes a larger share of a step.

</details>

## What to remember

- On this machine NVLink moves 274 GB/s between GPUs and the path from the host
  moves 23 GB/s, a ratio of 12.
- The topology matrix says which pairs of GPUs share a fast link. A timed copy says how
  fast the link is.
- Sending one gigabyte to a neighbouring GPU takes as long as about
  984 TFLOP of bf16 math.

These numbers decide where each technique can run. A technique that communicates on
every layer needs the direct link, and one that communicates once per step can tolerate
a slower path. The numbers hold for this machine only, so run the notebook and use your
own before you plan a training run. What remains open is how much data each technique
sends, which the later modules count one technique at a time.
