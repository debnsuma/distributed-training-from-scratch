# Context parallelism from scratch

![In plain words: Split the long text itself across GPUs. Every word still has to look at every other word, so the GPUs pass their pieces around a circle until each has seen them all.](../assets/callouts/08-context-parallelism-plain-words.svg)

A model is asked to read something long: a whole codebase, or a book. Say 65,536 tokens.
The weights fit on the GPU with room to spare. The job still runs out of memory, and it
does so inside attention.

![Double the prompt and the score table gets four times bigger](../assets/diagrams/cp-square.svg)

Attention compares every token with every other token. For 65,536 tokens that is a
table with 65,536 rows and 65,536 columns, for every head, in every layer. Nothing about
the model got bigger. Only the input did, and the table grows with the square of its
length.

Every technique so far splits the model or its stored state. None of them helps here,
because the thing that does not fit is not the model. Context parallelism splits the
input instead: one long sequence, cut into pieces, one piece per GPU.

## Skill map

What this module teaches, one line per skill. Rate yourself on each before you
start and again at the end: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Work out the size of the attention score table from the sequence length, and say when it stops fitting |
| 2 | Say which parts of a transformer need nothing from other GPUs when the sequence is split, and which one part does |
| 3 | Compute a softmax one block at a time, carrying a running maximum, a running total and a running output |
| 4 | Explain what travels around the ring in ring attention and what each GPU keeps |
| 5 | Compare gathering all keys with passing them round a ring, in memory and in time |
| 6 | Explain why the causal mask gives the GPUs unequal work, and how the token assignment fixes it |

## Words you will meet

| Word | What it means here |
|---|---|
| **Token** | A piece of text, roughly a word. A sequence is a run of tokens. |
| **Context** | The sequence the model is looking at. "Long context" means many tokens. |
| **Query, key, value** | Attention gives every token three vectors. A token's **query** says what it is looking for. Its **key** says what it offers. Its **value** is what it hands over if chosen. |
| **Score** | How well one token's query matches another token's key. One number per pair of tokens. |
| **Softmax** | The step that turns a row of scores into shares that add up to 1. A higher score gets a larger share. |
| **Causal mask** | The rule that a token may only look at tokens before it, never after. Language models are trained this way. |
| **Block** | A run of neighbouring tokens handled together. Here, the tokens one GPU holds. |
| **Ring** | GPUs arranged in a circle, each passing to the next. |

## A first look, fewer queries on each GPU

Start with the simplest experiment. On every GPU, make up random queries, keys and
values, and time attention twice: once with all `S` queries against all `S` keys, and
once with only `S / N` queries against all `S` keys, as if the sequence had been cut
into `N` pieces and this GPU had been given one.

| tokens | all the queries | 1/2 of the queries | memory saved |
|---|---|---|---|
| 1,024 | 584 MB, 2.4 ms | 312 MB, 1.4 ms | 47% |
| 2,048 | 2,184 MB, 9.6 ms | 1,128 MB, 4.9 ms | 48% |
| 4,096 | 8,456 MB, 33.3 ms | 4,296 MB, 17.1 ms | 49% |

Half the queries, half the score table, half the memory and about half the time. That is
the promise of context parallelism in one line: each GPU holds `S / N` rows of the table
in place of all `S`.

But look at what this experiment left out.

- The keys and values were made up on the spot. In a real model they belong to tokens,
  and the tokens are spread over the GPUs.
- Nothing was sent between GPUs.
- No answer was checked.

Each GPU still used **all** the keys. Where would it get them from?

## Cut the sequence, and see what breaks

![One long sequence, cut into pieces across the GPUs](../assets/diagrams/cp-chunks.svg)

Give each GPU a run of neighbouring tokens. For most of the model this just works.

![One block when the sequence stays split throughout](../assets/diagrams/cp-stack.svg)

Layer norm, the feed-forward network and the residual additions treat each token on its
own. A GPU runs them on its own tokens and needs nothing from anyone.

Attention is the exception, and it is an exception by design. Its whole job is to let a
token look at other tokens.

![Most of the keys a query needs live on another GPU](../assets/diagrams/cp-needs-keys.svg)

Think of a class where each student has a question and a fact. Every student has to
compare their question with every fact in the room, including the ones held by students
at other tables. The facts have to travel.

So the problem is narrow and exact: **every GPU has its own queries, and needs every
key and value.**

## The direct way, gather everything

The simplest answer: every GPU sends its keys and values to every other GPU with an
all-gather, and then attends as usual. On 8 GPUs with 4,096 tokens the result differs
from ordinary attention by at most 1e-06, which is rounding.

Each GPU now computes `S / N` rows of scores. But the block is still `S / N` rows by `S`
columns, and each GPU holds a copy of every key and value. For a long enough sequence
that is still too much.

## A softmax without the whole row

The obstacle is the softmax. To turn a score into a share you divide by the total over
the **whole row**, and the row covers every key. It looks as if you must have them all.

You do not. You can go through the keys one block at a time and keep three running
numbers for each query.

![Softmax one block at a time](../assets/diagrams/cp-blockwise.svg)

| Running number | What it is |
|---|---|
| `largest` | The largest score seen so far |
| `total` | The sum of `e^(score - largest)` over every key seen so far |
| `output` | The sum of `e^(score - largest) x value` over every key seen so far |

When a new block arrives, its largest score might beat the old one. If it does, the old
`total` and `output` were measured against the wrong reference, so shrink them both by
`e^(old largest - new largest)`. Then add the new block's contribution. After the last
block, divide once: `output / total`.

It is like keeping a running average of marks as papers come in, batch by batch. You do
not need all the papers on the desk at once. You need the count so far and the sum so
far.

Subtracting `largest` is there for safety. `e` raised to a large score overflows, and
measuring every score against the largest keeps the numbers between 0 and 1.

### Four scores, by hand

Take four scores that are the logs of 1, 3, 2 and 6, arriving two at a time.

The scores are logs of 1, 3, 2 and 6, so `e^score` is 1, 3,
2 and 6. All at once, the total is 12 and the shares are 1/12, 3/12, 2/12 and 6/12.

Block by block: after the first block the largest is `ln 3`, so the weights are 1/3 and
1 and the total is 1.3333. The second block raises the largest to `ln 6`. The old total
shrinks by 3/6 to 0.6667, the new block adds 2/6 + 6/6, and the total is 2. The answer
is the same 37 either way.

The order of the blocks does not matter, and no step needed more than one block of
scores in memory. That is exactly what a GPU with only its own queries needs.

The same running softmax is what Flash Attention uses inside one GPU, to work through
attention a tile at a time. Here the blocks come from other GPUs instead.

## Ring attention

Put the GPUs in a circle. Each one starts with its own keys and values in hand. At
every step it does two things at once: it folds the block in its hand into its running
answer, and it passes that block to its neighbour while receiving a new one from the
other side.

![Round the ring, every query meets every key](../assets/diagrams/cp-ring-steps.svg)

After `N` steps every block has visited every GPU, so every query has met every key.
Each GPU then divides once and has its exact answer.

![Ring attention, one step at a time](../assets/diagrams/cp-ring.gif)

No GPU ever holds more than two blocks of keys and values: the one it is using and the
one arriving. And its score table is `S / N` by `S / N`, one block against one block.

![Two ways to bring the keys and values together](../assets/diagrams/cp-timelines.svg)

On 8 GPUs with 4,096 tokens the ring's answer also differs from ordinary attention by
at most 1e-06.

One practical detail. A GPU starts its send and its receive without waiting for either.
If every GPU queued its send first, each send would be stuck behind a receive that had
not been queued yet, all the way round the circle, and the ring would freeze. So
even-numbered GPUs queue the send first and odd-numbered ones the receive first.

## The notebook

[`01_context_parallelism_from_scratch.ipynb`](01_context_parallelism_from_scratch.ipynb)
builds all of this and measures it. Its scripts are in `src/cp/`, and each one runs from
a terminal:

```bash
cd 08-context-parallelism/src/cp
uv run python -m torch.distributed.run --nproc_per_node 1 whole.py 65536
uv run python -m torch.distributed.run --nproc_per_node 2 naive.py
uv run python online_softmax.py
uv run python -m torch.distributed.run --nproc_per_node 8 gather.py 65536
uv run python -m torch.distributed.run --nproc_per_node 8 ring.py 65536 contiguous
uv run python -m torch.distributed.run --nproc_per_node 8 ring.py 65536 zigzag
uv run python -m torch.distributed.run --nproc_per_node 8 overlap.py
```

| Script | What it shows |
|---|---|
| `cp.py` | Shared by the others: who holds which tokens, and attention one block at a time |
| `whole.py` | One GPU doing the whole sequence, until the score table stops fitting |
| `naive.py` | The first look: fewer queries per GPU, nothing sent, nothing checked |
| `online_softmax.py` | The block-by-block softmax on numbers you can check by hand |
| `gather.py` | Context parallelism with an all-gather, checked against ordinary attention |
| `ring.py` | Ring attention, with either token assignment, checked the same way |
| `overlap.py` | Whether computing on a block hides the time to pass the next one |

### How long a sequence each one can take

| tokens | method | score block | score block GB | peak GB | ms |
|---|---|---|---|---|---|
| 16,384 | one GPU | 16,384 x 16,384 | 8.00 | 8.50 | 91 |
| 16,384 | all-gather, 8 GPUs | 2,048 x 16,384 | 1.00 | 1.13 | 17 |
| 16,384 | ring, 8 GPUs | 2,048 x 2,048 | 0.12 | 0.18 | 21 |
| 65,536 | one GPU | 65,536 x 65,536 | 128.00 | does not fit |  |
| 65,536 | all-gather, 8 GPUs | 8,192 x 65,536 | 16.00 | 16.88 | 183 |
| 65,536 | ring, 8 GPUs | 8,192 x 8,192 | 2.00 | 2.25 | 190 |

![The block of scores each method holds](../assets/results/08-context-parallelism/01_context_parallelism_from_scratch-1.png)

![What one GPU has to hold at once](../assets/diagrams/cp-memory.svg)

The three methods hold `S x S`, `S/N x S` and `S/N x S/N` scores. With `N` GPUs the
all-gather divides the table by `N` and the ring divides it by `N` squared. That is the
difference between a sequence that fits and one that does not.

## Does the passing slow it down

A ring takes `N` steps, and each step waits for a block to arrive. If the handoff took
as long as the computation, the ring would crawl.

It does not have to, because the two happen at the same time. While a GPU is computing
on the block in its hand, the next block is already on its way.

![A large enough block hides its own delivery](../assets/diagrams/cp-overlap.svg)

Whether the handoff is fully hidden depends on the block size `B`. Computing on a block
takes work that grows with `B x B`, since it is a `B` by `B` table of scores. Sending a
block moves data that grows with `B`. Make the block larger and the computation pulls
ahead. Past some size, the handoff always finishes first and costs nothing.

As a rule of thumb, take a block of `B` tokens and a hidden size `d`. Computing on it
costs about `4 x B x B x d` operations. The exchange moves about `4 x B x d` numbers,
one block of keys and one of values out, and the same in. So the exchange is hidden
once `B` is larger than the GPU's operations per second divided by the link's bandwidth
in numbers per second.

Measured on 8 GPUs:

| block, tokens | compute ms | exchange ms | both at once ms |
|---|---|---|---|
| 256 | 0.65 | 0.14 | 0.75 |
| 512 | 0.95 | 0.21 | 1.13 |
| 1,024 | 1.07 | 0.25 | 1.26 |
| 2,048 | 2.51 | 0.36 | 2.68 |
| 4,096 | 7.41 | 0.54 | 6.91 |
| 8,192 | 23.12 | 0.74 | 23.16 |
| 16,384 | 91.03 | 1.36 | 91.22 |

Where "both at once" is close to "compute", the exchange finished inside the time the
computation was already taking. On this machine, with GPUs joined by fast direct links,
that holds at every block size tried.

## The causal mask, and uneven work

So far nothing has been said about which scores are actually needed. A language model
is trained so that a token only looks at tokens **before** it. Half the table is never
used. The half that is used is a triangle, the scores on and below the diagonal.

![The causal mask gives the GPUs unequal work](../assets/diagrams/cp-causal.svg)

Cut the sequence into pieces in order and that half is shared out very unfairly. The
GPU with the first tokens has queries that may look at almost nothing. The GPU with the
last tokens has queries that look at everything.

A ring moves at the pace of its slowest member. If one GPU has eight times the work,
the others finish early and wait.

The fix is in how tokens are handed out. Give every GPU some tokens from the front of
the sequence and some from the back.

![Each GPU takes tokens from both ends](../assets/diagrams/cp-causal-striped.svg)

The picture deals the tokens out one at a time. The script uses a coarser version of
the same idea: each GPU gets one run of tokens from the front and the matching run from
the back, which balances the work just as well and keeps each GPU's tokens in two
neat pieces.

One trip round the ring with 65,536 tokens on 8 GPUs:

|  | scores, millions, in order | scores, millions, balanced | ms computing, in order | ms computing, balanced |
|---|---|---|---|---|
| GPU 0 | 67 | 302 | 25 | 109 |
| GPU 1 | 134 | 302 | 47 | 109 |
| GPU 2 | 201 | 302 | 69 | 108 |
| GPU 3 | 268 | 302 | 92 | 107 |
| GPU 4 | 336 | 302 | 116 | 107 |
| GPU 5 | 403 | 302 | 138 | 106 |
| GPU 6 | 470 | 302 | 160 | 105 |
| GPU 7 | 537 | 302 | 184 | 105 |

![Work per GPU in one trip round the ring](../assets/results/08-context-parallelism/01_context_parallelism_from_scratch-2.png)

With the tokens in order the last GPU computes 8 times as many scores as the
first, and the ring takes 190 ms. Balanced, it takes 118 ms.

![The same work in total, and nobody left waiting](../assets/diagrams/cp-work.svg)

The total number of scores is the same either way. In order, the last GPU does several
times the work of the first, and the ring takes as long as that GPU. Balanced, every GPU
does the same amount and the whole ring finishes sooner.

The outputs are still exact. Each query still meets exactly the keys it is allowed to
see. Only the seating plan changed.

## Where it fits

Context parallelism splits the input, and leaves the model whole on every GPU. That
makes it a partner to the techniques that split the model, not a replacement. A job
with long sequences and a large model uses both: the weights are cut one way and the
tokens another.

It costs one trip round the ring for every attention layer, forward and again on the
way back. It earns that cost only when sequences are long enough that the score table
is the thing that does not fit.

## Test yourself

Answer each one out loud or on paper before you open it. A question you cannot
answer points at the section to read again.

<details>
<summary><b>1.</b> A model has 8 heads and stores a score in 4 bytes. How much memory do the scores of one layer take for a sequence of 32,768 tokens?</summary>

8 x 32,768 x 32,768 x 4 bytes, which is about 34 billion bytes, or 32 GB. Twice the tokens of the 16,384 case, four times the memory.

</details>

<details>
<summary><b>2.</b> The sequence is split across GPUs. Which of these need data from another GPU: layer norm, the feed-forward network, attention, a residual addition?</summary>

Only attention. The other three work on one token at a time, so a GPU can run them on the tokens it holds.

</details>

<details>
<summary><b>3.</b> In the block-by-block softmax, a new block arrives whose largest score is higher than anything seen so far. What has to happen to the running total and output before the new block is added?</summary>

Both are multiplied by e^(old largest - new largest). They were measured against the old largest score, and this converts them to the new reference.

</details>

<details>
<summary><b>4.</b> With N GPUs and S tokens, how large is the block of scores one GPU holds under all-gather, and under the ring?</summary>

All-gather: S/N rows by S columns. Ring: S/N by S/N. The ring's block is N times smaller again.

</details>

<details>
<summary><b>5.</b> In ring attention, what travels and what stays put?</summary>

Keys and values travel, one block at a time. Each GPU's queries and its three running numbers stay where they are.

</details>

<details>
<summary><b>6.</b> Find the flaw: "Ring attention takes N steps where all-gather takes one, so it must be about N times slower."</summary>

Each ring step computes on a block N times smaller, so the total work is the same. And the passing happens while the GPU is computing, so most or all of it is hidden. Measured here, the ring was not slower.

</details>

<details>
<summary><b>7.</b> Find the flaw: "With a causal mask each GPU does the same amount of attention work, as long as each holds the same number of tokens."</summary>

Tokens late in the sequence may look at far more keys than tokens early in it. With the tokens handed out in order, the last GPU does several times the work of the first. Equal token counts are not equal work.

</details>

## What to remember

- The attention score table grows with the square of the sequence length. For long
  inputs it is the thing that does not fit, whatever the size of the model.
- Context parallelism splits the sequence across GPUs. Every operation that works one
  token at a time needs nothing more. Attention needs every key and value.
- A softmax can be computed one block at a time with a running maximum, a running
  total and a running output, dividing once at the end.
- Ring attention passes keys and values around a circle. A GPU's score block is
  `S/N` by `S/N`, where an all-gather's is `S/N` by `S`.
- The handoff overlaps with the computation, and for large enough blocks it is hidden.
- A causal mask gives later tokens more work. Handing each GPU tokens from both ends of
  the sequence evens it out.
