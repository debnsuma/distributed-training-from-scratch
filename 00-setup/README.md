# Meet your cluster

![In plain words: Before a road trip you check the car. Here you check the machine: how many GPUs, how they are wired together, and how fast data moves between them.](../assets/callouts/00-setup-plain-words.svg)

Before any parallelism strategy, one question decides which of them will work on your
machine: how fast can the GPUs talk to each other, compared with how fast they can
compute?

![Not every link runs at the same speed](../assets/diagrams/interconnect.svg)

## Skill map

What this module teaches, one line per skill. Rate yourself on each before you
start and again at the end: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Read a topology matrix and say which GPUs share a fast link |
| 2 | Measure GPU to GPU and GPU to host bandwidth yourself |
| 3 | Measure a GPU's compute throughput in fp32 and bf16 |
| 4 | Combine the two into the ratio that decides whether communication can be hidden |

## Why measure first

Every technique in this course moves data between GPUs. Gradients are summed across
them, weights are gathered from them, activations are handed from one to the next. Each
of those moves has a cost in seconds, and that cost is set by the wire.

Two GPUs in the same chassis can be joined by NVLink, which moves hundreds of gigabytes
a second, or only by PCIe through the host, which moves a tenth of that. The code is
identical. The step time is not.

So the first thing to know about a machine is three numbers.

| Number | What it limits |
|---|---|
| GPU to GPU bandwidth | Anything that gathers or scatters state between GPUs |
| GPU to host bandwidth | Anything that offloads state to CPU memory |
| Compute throughput | How much math is available to hide communication behind |

## The notebook

[`01_meet_your_cluster.ipynb`](01_meet_your_cluster.ipynb) measures all three.

1. **What hardware is this:** GPU model, memory, and the library versions in the
   environment.
2. **Which wire connects which pair:** `nvidia-smi topo -m` prints the topology matrix.
   An entry like `NV12` means twelve bonded NVLink lanes between that pair. `PHB` or
   `SYS` means the path goes through the host.
3. **Measure it:** A large tensor is copied between every pair of GPUs and timed. A
   topology matrix says what the link should do. A copy says what it does.
4. **The slow wire:** The same copy to and from host memory.
5. **The exchange rate:** Matmul throughput in fp32 and bf16, set against the
   bandwidth.

## What it measured here

On 8x A100-SXM4-80GB:

| Path | Measured |
|---|---|
| GPU to GPU, over NVLink | 272 GB/s |
| Host to GPU | 23 GB/s |
| GPU to host | 10 GB/s |
| Matmul, fp32 | 19 TFLOP/s |
| Matmul, bf16 | 265 TFLOP/s |

The GPU to GPU path is 12 times faster than the path through the host.
That one ratio is why moving a tensor to the CPU inside a training loop is so
expensive, and why a strategy that talks constantly is kept on the fast link.

In the time it takes to send one gigabyte to a neighbouring GPU, this machine can do
about 974 TFLOP of bf16 math. Communication is only free when there
is that much computation to run alongside it.

## Test yourself

Answer each one out loud or on paper before you open it. A question you cannot
answer points at the section to read again.

<details>
<summary><b>1.</b> You are handed a new machine with eight GPUs. What three numbers do you measure before planning a distributed training run, and what does each one limit?</summary>

GPU to GPU bandwidth limits anything that moves state between GPUs. GPU to host bandwidth limits anything that offloads to CPU memory. Compute throughput is how much math there is to run alongside communication.

</details>

<details>
<summary><b>2.</b> Two GPU pairs in one machine show `NV12` and `PHB` in the topology matrix. You have one technique that communicates on every layer and one that communicates once per step. Which goes on which pair?</summary>

The one that communicates on every layer goes on the `NV12` pair, the direct link. The once-per-step technique can tolerate the slower path through the host bridge.

</details>

<details>
<summary><b>3.</b> A colleague quotes the link's specified bandwidth. Why is that not enough?</summary>

A specification says what the link can do in ideal conditions. A timed copy includes driver overhead and contention and tells you what your code will actually get.

</details>

<details>
<summary><b>4.</b> The measured bf16 matmul rate is many times the fp32 rate on this GPU. What does that do to the compute-to-bandwidth ratio when you switch to bf16?</summary>

It raises it. The GPU does far more math in the time one gigabyte is on the wire, so a given amount of communication is a larger share of a step.

</details>

## What to remember

- Measure the interconnect before choosing a parallelism strategy.
- The topology matrix tells you which pairs share a fast link. A timed copy tells you
  how fast it is.
- What matters is the ratio of compute to bandwidth, not either number alone.
- Your numbers will differ from these. Run the notebook and use your own.
