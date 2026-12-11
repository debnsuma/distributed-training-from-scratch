# Collectives

Eight GPUs each hold a gradient. Before the optimizer can step, every one of them needs
the sum of all eight.

![Only one of these scales](../assets/diagrams/scaling.png)

The obvious way is for every GPU to send its gradient to every other GPU. That works,
and the traffic grows with the square of the GPU count. Sending everything to one GPU
and back is no better, because that one GPU becomes the bottleneck.

A collective is the answer. It is one operation that every process takes part in, with
the communication arranged so that no process is overloaded.

## Six operations

![Six operations, four ranks](../assets/diagrams/collectives-grid.png)

A process in a distributed job is called a **rank**. Each row in the picture is one
rank's buffer before and after.

| Collective | Each rank starts with | Each rank ends with |
|---|---|---|
| Broadcast | Nothing, except the source | A copy of the source's tensor |
| Scatter | Nothing, except the source | One slice of the source's tensor |
| Gather | Its own tensor | Nothing, except the destination, which has them all |
| All-gather | Its own slice | Every slice, concatenated |
| Reduce-scatter | A full tensor | One slice of the sum |
| All-reduce | A full tensor | The full sum |

Three of them carry most of distributed training.

- **All-reduce** averages gradients in data parallelism.
- **Reduce-scatter** sums gradients when each GPU only needs its own slice of the
  result.
- **All-gather** rebuilds a full tensor from the slices each GPU owns.

## The identity

![all-reduce = reduce-scatter + all-gather](../assets/diagrams/allreduce-identity.png)

An all-reduce is a reduce-scatter followed by an all-gather. The first half computes
the sum and leaves each rank with a slice of it. The second half hands every slice to
everyone.

This is how the ring algorithm implements all-reduce in the first place. It also means
any scheme that can do useful work between the two halves gets that work for no extra
communication.

## What a collective costs

![Ring all-reduce](../assets/diagrams/ring-allreduce.gif)

Arrange the ranks in a ring and cut the buffer into one chunk per rank. Each rank sends
one chunk to its neighbour at every step. After `N-1` steps every chunk has been summed
across all ranks, and after `N-1` more every rank holds every sum.

With a buffer of `D` bytes on `N` ranks:

| Collective | Bytes each rank sends |
|---|---|
| Broadcast | `(N-1)/N * D` |
| All-gather | `(N-1)/N * D` |
| Reduce-scatter | `(N-1)/N * D` |
| **All-reduce** | **`2(N-1)/N * D`** |

As `N` grows, `(N-1)/N` approaches one. The bytes each rank sends stop growing, which is
why a ring scales to thousands of GPUs. The number of steps does keep growing, so the
latency does not stay flat.

## The notebook

[`01_collectives_from_scratch.ipynb`](01_collectives_from_scratch.ipynb) runs all six
on real GPUs with `torch.distributed`, four ranks at a time.

1. **All six, live.** Each rank starts with a tensor filled with its own rank number,
   so the result of every collective can be read off the printout.
2. **The identity, checked.** One buffer is all-reduced directly. A copy of it is
   reduce-scattered and then all-gathered. The two results are compared bit for bit on
   every rank, and the notebook fails if they differ.
3. **The cost table**, with the ring animation next to the formula it explains.

## What to remember

- A collective is one operation every rank takes part in.
- All-reduce gives every rank the full sum. It is how gradients are averaged.
- `all-reduce = reduce-scatter + all-gather`, bit for bit.
- With a ring, the bytes per rank stop growing as ranks are added.
