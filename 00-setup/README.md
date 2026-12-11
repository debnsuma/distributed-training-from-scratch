# Meet your cluster

Before any parallelism strategy, one question decides which of them will work on your
machine: how fast can the GPUs talk to each other, compared with how fast they can
compute?

![Not every link runs at the same speed](../assets/diagrams/interconnect.png)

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

1. **What hardware is this.** GPU model, memory, and the library versions in the
   environment.
2. **Which wire connects which pair.** `nvidia-smi topo -m` prints the topology matrix.
   An entry like `NV12` means twelve bonded NVLink lanes between that pair. `PHB` or
   `SYS` means the path goes through the host.
3. **Measure it.** A large tensor is copied between every pair of GPUs and timed. A
   topology matrix says what the link should do. A copy says what it does.
4. **The slow wire.** The same copy to and from host memory.
5. **The exchange rate.** Matmul throughput in fp32 and bf16, set against the
   bandwidth.

## What it measured here

On 8x A100-SXM4-80GB:

| Path | Measured |
|---|---|
| GPU to GPU, over NVLink | 271 GB/s |
| Host to GPU | 23 GB/s |
| GPU to host | 9 GB/s |
| Matmul, fp32 | 19 TFLOP/s |
| Matmul, bf16 | 267 TFLOP/s |

The GPU to GPU path is 12 times faster than the path through the host.
That one ratio is why moving a tensor to the CPU inside a training loop is so
expensive, and why a strategy that talks constantly is kept on the fast link.

In the time it takes to send one gigabyte to a neighbouring GPU, this machine can do
about 983 TFLOP of bf16 math. Communication is only free when there
is that much computation to run alongside it.

## What to remember

- Measure the interconnect before choosing a parallelism strategy.
- The topology matrix tells you which pairs share a fast link. A timed copy tells you
  how fast it is.
- What matters is the ratio of compute to bandwidth, not either number alone.
- Your numbers will differ from these. Run the notebook and use your own.
