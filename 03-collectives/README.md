# Collectives

![In plain words: A collective is a group move, like a class passing papers along a row so that everybody ends up with the total. Every later technique is built from these moves.](../assets/callouts/03-collectives-plain-words.svg)

Eight GPUs each hold a gradient. Before the optimizer can step, every one of them needs
the sum of all eight.

![Only one of these scales](../assets/diagrams/scaling.svg)

The obvious way is for every GPU to send its gradient to every other GPU. That works,
and the traffic grows with the square of the GPU count. Sending everything to one GPU
and back is no better, because that one GPU becomes the bottleneck.

A collective is the answer. It is one operation that every process takes part in, with
the communication arranged so that no process is overloaded.

## Skill map

What this module teaches, one line per skill. Rate yourself on each before you
start and again at the end: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Describe each of the six collectives by what a rank starts and ends with |
| 2 | Explain why a ring scales where a central rank does not |
| 3 | State and verify `all-reduce = reduce-scatter + all-gather` |
| 4 | Derive what each rank sends in a ring all-reduce |

## Six operations

![Six operations, four ranks](../assets/diagrams/collectives-grid.svg)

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
  result. Think of it as an all-reduce followed by a split: the sum is still taken over
  the whole tensor, but each GPU receives only its own piece of it.
- **All-gather** rebuilds a full tensor from the slices each GPU owns.

## The identity

![all-reduce = reduce-scatter + all-gather](../assets/diagrams/allreduce-identity.svg)

An all-reduce is a reduce-scatter followed by an all-gather. The first half computes
the sum and leaves each rank with a slice of it. The second half hands every slice to
everyone.

This is how the ring algorithm implements all-reduce in the first place. It also means
any scheme that can do useful work between the two halves gets that work for no extra
communication.

### What a collective does not promise

A computer's decimal numbers are rounded, so the order of additions changes the last
digit: `(0.1 + 0.2) + 0.3` is `0.6000000000000001` and `0.1 + (0.2 + 0.3)` is
`0.6`. An all-reduce picks its own order. So a sum taken across eight
GPUs agrees with the same sum taken on one GPU to within rounding, not bit for bit.
Training on many GPUs is the same training, and its numbers still differ in the last
digits. This is why every check in this course compares with a tolerance.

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
on real GPUs with `torch.distributed`, four ranks at a time. The two scripts are in
`src/collectives/`:

```bash
cd 03-collectives/src/collectives
uv run python -m torch.distributed.run --nproc_per_node 4 collectives_demo.py
uv run python -m torch.distributed.run --nproc_per_node 4 allreduce_identity.py
```

1. **All six, live:** Each rank starts with a tensor filled with its own rank number,
   so the result of every collective can be read off the printout.
2. **The identity, checked:** One buffer is all-reduced directly. A copy of it is
   reduce-scattered and then all-gathered. The two results are compared bit for bit on
   every rank, and the notebook fails if they differ.
3. **The cost table**, with the ring animation next to the formula it explains.

## Test yourself

Answer each one out loud or on paper before you open it. A question you cannot
answer points at the section to read again.

<details>
<summary><b>1.</b> Eight ranks each hold a gradient. Which collective leaves every rank with the sum, which leaves every rank with one eighth of the sum, and which turns the second situation into the first?</summary>

All-reduce leaves every rank with the sum. Reduce-scatter leaves each with one eighth of it. All-gather, applied to those pieces, gives every rank the whole sum.

</details>

<details>
<summary><b>2.</b> With a ring, each rank sends `2(N-1)/N` times the buffer for an all-reduce. What does it send for a reduce-scatter alone?</summary>

`(N-1)/N` times the buffer. A reduce-scatter is the first of the two passes around the ring.

</details>

<details>
<summary><b>3.</b> Sending everything to rank 0 and back gives the right answer. What exactly goes wrong as ranks are added?</summary>

Rank 0's link has to carry every other rank's buffer in and the result back out, so the load on one link grows with the number of ranks while the others wait.

</details>

<details>
<summary><b>4.</b> A scheme only needs each rank to end up with its own slice of a sum. How much communication does it save compared with an all-reduce?</summary>

Half. It can stop after the reduce-scatter and skip the all-gather.

</details>

<details>
<summary><b>5.</b> The identity check in the notebook uses integer tensors. Why does that matter?</summary>

Integer addition is exact, so the two results can be compared bit for bit. With floats, a different order of additions can differ in the last bits and the check would need a tolerance.

</details>

## What to remember

- A collective is one operation every rank takes part in.
- All-reduce gives every rank the full sum. It is how gradients are averaged.
- `all-reduce = reduce-scatter + all-gather`, bit for bit.
- With a ring, the bytes per rank stop growing as ranks are added.
