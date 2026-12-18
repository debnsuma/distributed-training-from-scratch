# Collectives

![In plain words: A collective is a group operation, like a class passing papers along a row until everybody holds the total. Every later technique is built from these operations.](../assets/callouts/03-collectives-plain-words.svg)

Eight graphics processing units (GPUs) each hold a gradient, and before the optimizer
can step, every one of them needs the sum of all eight. A **collective** does this kind
of job: it is one operation that every process takes part in, with the communication
arranged so that no process is overloaded. This page covers six collectives, what each
costs in bytes, and one identity that the notebook checks bit for bit on four GPUs: an
all-reduce equals a reduce-scatter followed by an all-gather. Figure 1 shows why
the arrangement of the communication matters.

![Only one of these scales](../assets/diagrams/scaling.svg)

<sub><b>Figure 1.</b> Two ways to give every GPU the same sum, drawn for six processes. On the left every process sends its buffer to process 0, so one GPU receives every message and its load grows with each GPU added. On the right each process talks only to its neighbour in a ring, so the load on each GPU stops growing.</sub>

Two direct approaches work and do not scale. If every GPU sends its gradient to every
other GPU, the traffic grows with the square of the GPU count. If every GPU sends its
gradient to one GPU and waits for the result, that one GPU becomes the bottleneck. A
collective avoids both by spreading the traffic evenly over all the links.

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Describe each of the six collectives by what a rank starts and ends with |
| 2 | Explain why a ring scales where a central rank does not |
| 3 | State and verify `all-reduce = reduce-scatter + all-gather` |
| 4 | Derive the bytes each rank sends in a ring all-reduce |

## Six operations

A process in a distributed job is called a **rank**, and in this course each rank
drives one GPU. A collective is defined by what each rank holds before it and after it.
Figure 2 draws six of them on four ranks.

![Six operations, four ranks](../assets/diagrams/collectives-grid.svg)

<sub><b>Figure 2.</b> Six collectives on four ranks. Each row is the buffer of one rank, before the operation on the left and after it on the right. The operations differ only in what each rank starts with and what it ends with.</sub>

The table states the same thing in words. Read each row as a before and an after.

| Collective | Each rank starts with | Each rank ends with |
|---|---|---|
| Broadcast | Nothing, except the source | A copy of the tensor of the source |
| Scatter | Nothing, except the source | One slice of the tensor of the source |
| Gather | Its own tensor | Nothing, except the destination, which has them all |
| All-gather | Its own slice | Every slice, concatenated |
| Reduce-scatter | A full tensor | One slice of the sum |
| All-reduce | A full tensor | The full sum |

Three of them carry most of distributed training.

- **All-reduce:** it averages gradients in data parallelism.
- **Reduce-scatter:** it sums gradients when each GPU needs only its own slice of the
  result. Think of it as an all-reduce followed by a split. The sum is still taken over
  the whole tensor, and each GPU receives only its own piece of it.
- **All-gather:** it rebuilds a full tensor from the slices each GPU owns.

## The identity

An all-reduce is a reduce-scatter followed by an all-gather, as Figure 3 shows.
The first half computes the sum and leaves each rank with one slice of it. The second
half hands every slice to every rank.

![all-reduce = reduce-scatter + all-gather](../assets/diagrams/allreduce-identity.svg)

<sub><b>Figure 3.</b> An all-reduce split into its two halves on four ranks. The reduce-scatter sums the buffers and leaves each rank one slice of the sum, and the all-gather hands every slice to every rank. Each half moves half the bytes, so a rank that needs only its own slice can stop after the first.</sub>

The identity is not a coincidence, because the ring algorithm implements all-reduce as
exactly these two halves. It has a practical consequence. Any scheme that can do useful
work between the two halves gets that work for no extra communication. A scheme that
needs only the slices can skip the second half and send half the bytes.

## What a collective does not promise

A collective does not promise the same bits as a sum taken on one GPU. A computer
rounds decimal numbers, so the order of additions changes the last digit:
`(0.1 + 0.2) + 0.3` is `0.6000000000000001` and `0.1 + (0.2 + 0.3)` is
`0.6`. An all-reduce picks its own order. A sum taken across eight
GPUs therefore agrees with the same sum taken on one GPU to within rounding, not bit
for bit. Training on many GPUs is the same training, and its numbers still differ in
the last digits, which is why every check in this course compares with a tolerance.

## What a collective costs

The ring algorithm sets the cost of an all-reduce, and Figure 4 animates it.
Arrange the ranks in a ring and cut the buffer into one chunk per rank. Each rank sends
one chunk to its neighbour at every step. After `N-1` steps every chunk has been summed
across all ranks, and after `N-1` more every rank holds every sum.

![Ring all-reduce](../assets/diagrams/ring-allreduce.gif)

<sub><b>Figure 4.</b> Ring all-reduce. The buffer is cut into one chunk per rank, and each rank sends one chunk to its neighbour per step. After `N-1` steps every chunk holds the full sum, and `N-1` more steps hand every sum to every rank.</sub>

The table gives the bytes each rank sends for a buffer of `D` bytes on `N` ranks. The
all-reduce row is twice the others because it is two passes around the ring.

| Collective | Bytes each rank sends |
|---|---|
| Broadcast | `(N-1)/N * D` |
| All-gather | `(N-1)/N * D` |
| Reduce-scatter | `(N-1)/N * D` |
| All-reduce | `2(N-1)/N * D` |

As `N` grows, `(N-1)/N` approaches one. The bytes each rank sends stop growing, which is
why a ring scales to thousands of GPUs. The ring does have a cost that keeps growing.
The number of steps rises with `N`, so the latency does not stay flat.

## The notebook

[`01_collectives_from_scratch.ipynb`](01_collectives_from_scratch.ipynb) runs all six
collectives on real GPUs with `torch.distributed`, four ranks at a time. The two
scripts are in `src/collectives/`:

```bash
cd 03-collectives/src/collectives
uv run python -m torch.distributed.run --nproc_per_node 4 collectives_demo.py
uv run python -m torch.distributed.run --nproc_per_node 4 allreduce_identity.py
```

The notebook has three parts.

1. **All six, live:** each rank starts with a tensor filled with its own rank number,
   so the result of every collective can be read off the printout.
2. **The identity, checked:** one buffer is all-reduced directly. A copy of it is
   reduce-scattered and then all-gathered. The two results are compared bit for bit on
   every rank, and the notebook fails if they differ. The buffers hold integers, and
   integer addition is exact, so no tolerance is needed here.
3. **The cost table:** the ring animation sits next to the formula it explains.

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> Eight ranks each hold a gradient. Which collective leaves every rank with the sum, which leaves every rank with one eighth of the sum, and which turns the second situation into the first?</summary>

All-reduce leaves every rank with the sum. Reduce-scatter leaves each rank with one eighth of it. All-gather, applied to those pieces, gives every rank the whole sum.

</details>

<details>
<summary><b>2.</b> With a ring, each rank sends `2(N-1)/N` times the buffer for an all-reduce. What does it send for a reduce-scatter alone?</summary>

It sends `(N-1)/N` times the buffer. A reduce-scatter is the first of the two passes around the ring.

</details>

<details>
<summary><b>3.</b> Sending everything to rank 0 and back gives the right answer. What goes wrong as ranks are added?</summary>

The link of rank 0 has to carry the buffer of every other rank in and the result back out. The load on that one link grows with the number of ranks while the other ranks wait.

</details>

<details>
<summary><b>4.</b> A scheme needs each rank to end with only its own slice of a sum. How much communication does it save compared with an all-reduce?</summary>

It saves half. The scheme can stop after the reduce-scatter and skip the all-gather.

</details>

<details>
<summary><b>5.</b> The identity check in the notebook uses integer tensors. Why does that matter?</summary>

Integer addition is exact, so the two results can be compared bit for bit. With floating-point numbers, a different order of additions can change the last bits and the check would need a tolerance.

</details>

## What to remember

- A collective is one operation that every rank takes part in.
- All-reduce gives every rank the full sum. It is how gradients are averaged.
- `all-reduce = reduce-scatter + all-gather`. The notebook confirms it bit for bit on
  integer buffers.
- With a ring, each rank sends at most `2D` bytes for an all-reduce, however many ranks
  there are.

These results set the price of every technique that follows. A technique that needs the
full sum on every rank pays for an all-reduce, and one that needs only a slice per rank
pays half. The ring keeps the bytes per rank flat and lets the number of steps grow, so
at large rank counts latency becomes the limit. Floating-point sums across ranks match
a single-GPU sum only to within rounding, so compare them with a tolerance.
