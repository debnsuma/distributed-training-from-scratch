# Context parallelism from scratch

![In plain words: The long text itself is split across the GPUs. Every word still has to look at every other word, so the GPUs pass their pieces around a ring until each has seen them all.](../assets/callouts/08-context-parallelism-plain-words.svg)

A long input can run out of memory inside attention even when the weights fit on the
GPU with room to spare. Attention scores every token against every other token, so its
score table grows with the square of the sequence length. Context parallelism cuts the
sequence into pieces, one piece per GPU, and ring attention passes keys and values
round the GPUs so that each one holds only a small block of that table. With the 8
heads and 4 bytes a score used here, 65,536 tokens need 128 GB of scores on one GPU,
more than an 80 GB GPU has. On `N` GPUs the ring holds a block `N` squared times
smaller and still gives the answer of ordinary attention, to within rounding.

Picture a model that reads a whole codebase or a book. Nothing about the model gets
bigger. Only the input does. As Figure 1 shows, twice the tokens means twice the
rows and twice the columns of scores, for every head, in every layer.

![Double the prompt and the score table gets four times bigger](../assets/diagrams/cp-square.svg)

<sub><b>Figure 1.</b> The attention score table of one layer at four sequence lengths, drawn to scale for 32 heads at 2 bytes a score, beside the 80 GB of one GPU. Each doubling of the tokens makes the table four times larger, so a long enough sequence outgrows the GPU whatever the size of the model.</sub>

Splitting the model or its stored state does not help here, because the thing that
does not fit is not the model. Context parallelism splits the input instead: one long
sequence, cut into pieces, one piece per GPU. Every step of the model except attention
then runs unchanged on each piece.

The numbers on this page are measured on one machine with 8 A100 GPUs joined by
NVLink, with 8 heads and 4 bytes a score. At 65,536 tokens the scores of one layer
take 128.00 GB on one GPU, 16.00 GB on each GPU with an
all-gather and 2.00 GB on each GPU with the ring. Giving each GPU tokens
from both ends of the sequence then cuts one trip round the ring from
190 ms to 120 ms.

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Work out the size of the attention score table from the sequence length, and say when it stops fitting |
| 2 | Say which parts of a transformer need nothing from other GPUs when the sequence is split, and which one part does |
| 3 | Compute a softmax one block at a time, carrying a running maximum, a running total and a running output |
| 4 | Explain what travels round the ring in ring attention and what each GPU keeps |
| 5 | Compare gathering all keys with passing them round a ring, in memory and in time |
| 6 | Explain why the causal mask gives the GPUs unequal work, and how the token assignment fixes it |

## Words you will meet

The table defines each term this page uses.

| Word | What it means here |
|---|---|
| **Token** | A piece of text, roughly a word. A sequence is a run of tokens. |
| **Context** | The sequence the model is looking at. "Long context" means many tokens. |
| **Query, key, value** | Attention gives every token three vectors. The query says what the token is looking for. The key says what it offers. The value is what it hands over if chosen. |
| **Head** | One of several copies of attention that run side by side in a layer. Each head has its own scores. |
| **Score** | How well one token's query matches another token's key. One number per pair of tokens. |
| **Softmax** | The step that turns a row of scores into shares that add up to 1. A higher score gets a larger share. |
| **Causal mask** | The rule that a token may only look at tokens before it, never after. Language models are trained this way. |
| **Block** | A run of neighbouring tokens handled together. Here, the tokens one GPU holds. |
| **Ring** | GPUs arranged in a circle, each passing to the next. |
| **`S` and `N`** | The number of tokens in the sequence, and the number of GPUs. |

## Fewer queries per GPU

A GPU that scores only its share of the queries holds only its share of the score
table, and the simplest experiment shows it. On every GPU, `naive.py` makes up random
queries, keys and values and times attention twice. The first run scores all `S`
queries against all `S` keys. The second scores only `S / N` queries against all `S`
keys, as if the sequence were cut into `N` pieces and this GPU held one. The table
gives the peak memory and the time of both runs at three sequence lengths.

| tokens | all the queries | 1/2 of the queries | memory saved |
|---|---|---|---|
| 1,024 | 584 MB, 2.5 ms | 312 MB, 1.4 ms | 47% |
| 2,048 | 2,184 MB, 9.6 ms | 1,128 MB, 4.5 ms | 48% |
| 4,096 | 8,456 MB, 33.4 ms | 4,296 MB, 17.1 ms | 49% |

With half the queries, the score table and the memory fall by half and the time by
about half. That is what context parallelism offers: each GPU holds `S / N` rows of the
table in place of all `S`.

The experiment leaves out three things that a real model cannot:

- It makes up the keys and values on each GPU, where a real model spreads them over
  the GPUs with their tokens.
- It sends nothing between GPUs.
- It checks no answer against ordinary attention.

Each GPU still used all `S` keys, and in a real model most of those keys sit on other
GPUs. The saving is real only if the keys can reach each GPU at a cost it can afford.

## What the split breaks

Cutting the sequence leaves most of the model untouched and breaks one step, attention.
Give each GPU a run of neighbouring tokens, as in Figure 2. Each GPU computes the
queries, keys and values of its own tokens and holds nothing else.

![One long sequence, cut into pieces across the GPUs](../assets/diagrams/cp-chunks.svg)

<sub><b>Figure 2.</b> A sequence of 16 tokens cut across 4 GPUs. Each GPU holds a run of 4 neighbouring tokens with the queries (Q), keys (K) and values (V) of those tokens, and nothing that belongs to another GPU.</sub>

Most of the model works on such a piece without change. Layer norm, the feed-forward
network and the residual additions treat each token on its own, so a GPU runs them on
the tokens it holds and needs nothing from any other GPU. Figure 3 lays out one
transformer block and marks the one exception. Attention is an exception by design,
because its job is to let a token look at other tokens.

![One block when the sequence stays split throughout](../assets/diagrams/cp-stack.svg)

<sub><b>Figure 3.</b> One transformer block when the sequence stays split across GPUs. Layer norm, the query, key and value projections, the output projection and the feed-forward network run on a GPU's own tokens. Attention, in amber, is the only step that uses the network, because it has to look at tokens another GPU holds.</sub>

Figure 4 counts how much attention needs from elsewhere. Think of a class
where each student has a question and a fact. Every student compares their question
with every fact in the room, including the facts held by students at other tables, so
the facts have to travel. In the same way, every GPU has its own queries and needs
every key and value. How do they reach it?

![Most of the keys a query needs live on another GPU](../assets/diagrams/cp-needs-keys.svg)

<sub><b>Figure 4.</b> The scores a language model needs for 16 tokens on 4 GPUs, with queries as rows and keys as columns, each grouped by the GPU that holds them. The empty upper half is the future, which a query may not look at. The list on the right counts, for each GPU, how many of its scores use keys held on another GPU.</sub>

## Gather everything first

The direct answer is an all-gather: every GPU sends its keys and values to every other
GPU, and then each one attends as usual. On 8 GPUs with 4,096 tokens the result differs
from ordinary attention by at most 1e-06, which is rounding. Each
GPU now computes `S / N` rows of scores. The block is still `S / N` rows by `S` columns,
and each GPU holds a copy of every key and value. For a long enough sequence that is
still too much.

## A softmax without the whole row

A softmax can be computed one block of keys at a time, so a GPU never needs a whole row
of scores in memory. The obstacle looks real at first. To turn a score into a share,
the softmax divides by the total over the whole row, and the row covers every key. The
way round it is to go through the keys block by block and keep three running numbers
for each query, as Figure 5 shows.

![Softmax one block at a time](../assets/diagrams/cp-blockwise.svg)

<sub><b>Figure 5.</b> A softmax computed one block at a time, on four scores that arrive two at a time. Each block brings its weights and values, and three running numbers are carried forward. One division after the last block gives the same answer as a softmax over the whole row.</sub>

The table says what each running number holds.

| Running number | What it is |
|---|---|
| `largest` | The largest score seen so far |
| `total` | The sum of `e^(score - largest)` over every key seen so far |
| `output` | The sum of `e^(score - largest) x value` over every key seen so far |

When a new block arrives, its largest score may beat the old one. The old `total` and
`output` were then measured against the wrong reference, so both shrink by
`e^(old largest - new largest)`. The new block's contribution is added next. After the
last block one division, `output / total`, gives the answer.

The method resembles keeping a running average of marks as papers come in, batch by
batch. Not every paper has to be on the desk at once. The count so far and the sum so
far are enough. Subtracting `largest` is there for safety: `e` raised to a large score
overflows, and measuring every score against the largest keeps each weight between 0
and 1.

**Four scores by hand:** `online_softmax.py` checks the method on four scores that
arrive two at a time.

The scores are logs of 1, 3, 2 and 6, so `e^score` is 1, 3,
2 and 6. All at once, the total is 12 and the shares are 1/12, 3/12, 2/12 and 6/12.
With the values 12, 24, 36 and 48, the answer is 37.

Block by block, the same answer appears. After the first block the largest score is
`ln 3`, so the weights are 1/3 and 1 and the total is 1.3333. The second block raises
the largest to `ln 6`. The old total shrinks by 3/6 to 0.6667, the new block adds
2/6 + 6/6, and the total is 2. The running output divided by that total is 37 again.

The order of the blocks does not matter, and no step needs more than one block of
scores in memory. A GPU that holds only its own queries needs exactly this. Flash
Attention uses the same running softmax inside one GPU, to work through attention a
tile at a time. Here the blocks come from other GPUs instead.

## Ring attention

Ring attention delivers every key and value to every GPU one block at a time, so no GPU
holds them all. Put the GPUs in a circle. Each one starts with its own keys and values
in hand. At every step it does two things at once: it folds the block in its hand into
its running answer, and it passes that block to its neighbour while it receives a new
one from the other side. Figure 6 lists the block each GPU holds at each step.

![Round the ring, every query meets every key](../assets/diagrams/cp-ring-steps.svg)

<sub><b>Figure 6.</b> The block of keys and values (K and V) each of 4 GPUs holds at each step of the ring, with GPUs as columns and steps as rows. Each GPU starts with its own block and receives its neighbour's block between steps. After 4 steps every query has met every key it may look at.</sub>

After `N` steps every block has visited every GPU, so every query has met every key.
Each GPU then divides once and has its exact answer. Figure 7 plays the same
steps as an animation, in which the queries never move.

![Ring attention, one step at a time](../assets/diagrams/cp-ring.gif)

<sub><b>Figure 7.</b> Ring attention on 4 GPUs, one step at a time. The queries stay on their GPU while the blocks of keys and values move round the ring. Amber marks a block that arrived over the network, and the bar under each GPU fills as its queries meet more keys.</sub>

No GPU ever holds more than two blocks of keys and values: the one in use and the one
arriving. Its score block is `S / N` by `S / N`, one block of queries against one block
of keys. Figure 8 compares the ring with the all-gather in time. The
all-gather does one large transfer before any computing, and the ring spreads small
exchanges under the computing.

![Two ways to bring the keys and values together](../assets/diagrams/cp-timelines.svg)

<sub><b>Figure 8.</b> All-gather and the ring as timelines, each with a compute lane and a network lane in amber. All-gather fetches every key and value first and then computes, with every key held at once. The ring exchanges one block per step while it computes, and holds one extra block.</sub>

On 8 GPUs with 4,096 tokens the ring's answer also differs from ordinary attention by
at most 1e-06. One practical detail matters when the ring runs on real
GPUs. A GPU starts its send and its receive without waiting for either. If every GPU
queued its send first, each send would wait behind a receive that was not queued yet,
all the way round the circle, and the ring would freeze. Even-numbered GPUs therefore
queue the send first, and odd-numbered GPUs queue the receive first.

## Run the notebook

[`01_context_parallelism_from_scratch.ipynb`](01_context_parallelism_from_scratch.ipynb)
builds each step above and measures it. Its scripts are in `src/cp/`, and each one runs
from a terminal:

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

The table says what each script shows.

| Script | What it shows |
|---|---|
| `cp.py` | Shared by the others: which GPU holds which tokens, and attention one block at a time |
| `whole.py` | One GPU doing the whole sequence, until the score table stops fitting |
| `naive.py` | The first look: fewer queries per GPU, nothing sent, nothing checked |
| `online_softmax.py` | The block-by-block softmax on numbers that can be checked by hand |
| `gather.py` | Context parallelism with an all-gather, checked against ordinary attention |
| `ring.py` | Ring attention, with either token assignment, checked the same way |
| `overlap.py` | Whether computing on a block hides the time to exchange the next one |

## How long a sequence fits

The three methods differ most in the longest sequence each can take. For two lengths,
the table gives the score block one GPU holds, the size of that block, the peak memory
of the run and its time. Figure 9 plots the block sizes.

| tokens | method | score block | score block GB | peak GB | ms |
|---|---|---|---|---|---|
| 16,384 | one GPU | 16,384 x 16,384 | 8.00 | 8.50 | 91 |
| 16,384 | all-gather, 8 GPUs | 2,048 x 16,384 | 1.00 | 1.13 | 17 |
| 16,384 | ring, 8 GPUs | 2,048 x 2,048 | 0.12 | 0.18 | 22 |
| 65,536 | one GPU | 65,536 x 65,536 | 128.00 | does not fit |  |
| 65,536 | all-gather, 8 GPUs | 8,192 x 65,536 | 16.00 | 16.88 | 190 |
| 65,536 | ring, 8 GPUs | 8,192 x 8,192 | 2.00 | 2.25 | 190 |

![The block of scores each method holds](../assets/results/08-context-parallelism/01_context_parallelism_from_scratch-1.png)

<sub><b>Figure 9.</b> Memory for the scores one GPU holds at 16,384 and 65,536 tokens, with 8 heads and 4 bytes a score, for one GPU, all-gather on 8 GPUs and the ring on 8 GPUs. The vertical axis is logarithmic. At 65,536 tokens the block shrinks from 128.00 GB on one GPU to 16.00 GB with all-gather and 2.00 GB with the ring.</sub>

The three methods hold `S x S`, `S/N x S` and `S/N x S/N` scores, and Figure 10
draws the three to scale. With `N` GPUs the all-gather divides the table by `N` and the
ring divides it by `N` squared. For a long sequence that is the difference between
fitting and not fitting.

![What one GPU has to hold at once](../assets/diagrams/cp-memory.svg)

<sub><b>Figure 10.</b> The scores one GPU holds at once under each method, to scale for 4 GPUs: the whole table on one GPU, a strip of it with all-gather, and one small block with the ring. With `N` GPUs the strip is 1/`N` of the table and the block is 1/`N` squared.</sub>

The saving is in memory, not in time. Compare the `ms` column for the ring and the
all-gather at the same length: the two do the same amount of computing, and the ring
adds one exchange per step. Does that exchange slow the ring down?

## Does the exchange slow the ring?

The exchange costs little when it overlaps with the computation, and this section
measures how much it overlaps. A ring takes `N` steps, and each step needs a block to
arrive. If a GPU waited for each block, every exchange would add to the run time. It
does not have to wait, because the two happen at the same time: while a GPU computes
on the block in its hand, the next block is already on its way. Figure 11 shows
when that is enough.

![A large enough block hides its own delivery](../assets/diagrams/cp-overlap.svg)

<sub><b>Figure 11.</b> Compute and network timelines of a ring with small blocks (top) and large blocks (bottom). With small blocks the exchange outlasts the computation and the GPU waits. With large blocks the next block is already there when the computation ends, because the computation grows with the square of the block and the exchange only with the block.</sub>

Whether the exchange is fully hidden depends on the block size `B`. Computing on a
block takes work that grows with `B x B`, since it fills a `B` by `B` table of scores.
Sending a block moves data that grows with `B`. A larger block lets the computation
pull ahead, and past some size the exchange always finishes first and costs nothing.

As a rule of thumb, take a block of `B` tokens and a hidden size `d`. Computing on it
costs about `4 x B x B x d` operations. The exchange moves about `4 x B x d` numbers:
one block of keys and one of values out, and the same in. The exchange is therefore
hidden once `B` is larger than the GPU's operations per second divided by the link's
bandwidth in numbers per second.

`overlap.py` times computing on a block, exchanging a block with the neighbours, and
doing both together. The table gives the three times on 8 GPUs for each block size.

| block, tokens | compute ms | exchange ms | both at once ms |
|---|---|---|---|
| 256 | 0.68 | 0.15 | 0.78 |
| 512 | 0.97 | 0.22 | 1.15 |
| 1,024 | 1.10 | 0.27 | 1.27 |
| 2,048 | 2.52 | 0.35 | 2.70 |
| 4,096 | 7.25 | 0.53 | 7.36 |
| 8,192 | 23.15 | 0.74 | 23.19 |
| 16,384 | 91.04 | 1.36 | 91.19 |

Where "both at once" is close to "compute", the exchange finished inside the time the
computation already took. Where it exceeds "compute" by about the "exchange" time, the
exchange was not hidden. On this machine, with GPUs joined by fast direct links, the
exchange is cheap at every block size tried, so little time is lost in either case.

## The causal mask makes work uneven

A causal mask gives the GPUs unequal amounts of work when the tokens are handed out in
order. A language model is trained so that a token only looks at tokens before it. Half
the score table is therefore never used, and the used half is a triangle: the scores on
and below the diagonal. Figure 12 colours that triangle by the GPU that computes
each score.

![The causal mask gives the GPUs unequal work](../assets/diagrams/cp-causal.svg)

<sub><b>Figure 12.</b> The scores each of 4 GPUs computes under a causal mask, for 16 tokens. Each cell is one score, coloured by the GPU that holds its query, and the list beside each grid counts the scores per GPU. With the tokens in order (left) the last GPU computes several times as many scores as the first. With half early and half late tokens on each GPU (right) the counts are equal.</sub>

Cut in order, the triangle is shared out unevenly. The GPU with the first tokens has
queries that look at almost nothing, and the GPU with the last tokens has queries that
look at everything. A ring moves at the pace of its slowest member. If one GPU has
eight times the work, the others finish early and wait.

The fix lies in how the tokens are handed out. Give every GPU some tokens from the
front of the sequence and some from the back, as in Figure 13. Each GPU then
holds early tokens, which look at few keys, and late tokens, which look at many.

![Each GPU takes tokens from both ends](../assets/diagrams/cp-causal-striped.svg)

<sub><b>Figure 13.</b> The same causal mask with the tokens in order (left) and dealt out one at a time in a zig-zag, forwards then backwards (right). The total number of scores is the same, and in the zig-zag every GPU computes an equal share of them.</sub>

The picture deals the tokens out one at a time. The script uses a coarser version of
the same idea: each GPU gets one run of tokens from the front and the matching run from
the back. That assignment balances the work as well, and it keeps each GPU's tokens in
two contiguous pieces.

The table follows one trip round the ring with 65,536 tokens on 8 GPUs. It gives the
scores each GPU computes and the time it spends computing, under both assignments.
Figure 14 plots the times.

|  | scores, millions, in order | scores, millions, balanced | ms computing, in order | ms computing, balanced |
|---|---|---|---|---|
| GPU 0 | 67 | 302 | 24 | 110 |
| GPU 1 | 134 | 302 | 47 | 109 |
| GPU 2 | 201 | 302 | 70 | 108 |
| GPU 3 | 268 | 302 | 92 | 107 |
| GPU 4 | 336 | 302 | 115 | 107 |
| GPU 5 | 403 | 302 | 138 | 106 |
| GPU 6 | 470 | 302 | 160 | 105 |
| GPU 7 | 537 | 302 | 184 | 105 |

![Work per GPU in one trip round the ring](../assets/results/08-context-parallelism/01_context_parallelism_from_scratch-2.png)

<sub><b>Figure 14.</b> Time each of 8 GPUs spends computing in one trip round the ring at 65,536 tokens, with the tokens in order and with the balanced assignment. In order, the last GPU computes 8 times as many scores as the first and the ring takes 190 ms. Balanced, the GPUs share the scores evenly and the ring takes 120 ms.</sub>

With the tokens in order the last GPU computes 8 times as many scores as the
first, and the ring takes 190 ms. Balanced, it takes 120 ms.
The ring is as slow as its busiest GPU, so the in-order time follows the last GPU.

The total number of scores is the same under both assignments, and Figure 15 shows
how each assignment spreads them over the steps of the ring. In order, the last GPU
does several times the work of the first, and the ring takes as long as that GPU.
Balanced, every GPU does the same amount and the whole ring finishes sooner.

![The same work in total, and nobody left waiting](../assets/diagrams/cp-work.svg)

<sub><b>Figure 15.</b> The part of each score block a GPU computes at each step of the ring, on 4 GPUs, with the tokens in order (left) and with half early and half late tokens on each GPU (right). The total work is the same on both sides. The slowest GPU does less on the right, and a ring moves at the pace of its slowest GPU.</sub>

The outputs are still exact under the balanced assignment. Each query still meets
exactly the keys it may look at, and the running softmax does not depend on the order
in which they arrive. Only the seating plan changes.

## Where it fits

Context parallelism splits the input and leaves the model whole on every GPU. It
therefore works alongside the techniques that split the model, and does not replace
them. A job with long sequences and a large model uses both: the weights are cut one
way and the tokens another. The cost is one trip round the ring for every attention
layer, in the forward pass and again in the backward pass. That cost is worth paying
only when sequences are long enough for the score table to be what does not fit.

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> A model has 8 heads and stores a score in 4 bytes. How much memory do the scores of one layer take for a sequence of 32,768 tokens?</summary>

8 x 32,768 x 32,768 x 4 bytes, which is about 34 billion bytes, or 32 GB. That is twice the tokens of the 16,384 case and four times the memory.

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

Under all-gather it is S/N rows by S columns. Under the ring it is S/N by S/N, which is N times smaller again.

</details>

<details>
<summary><b>5.</b> In ring attention, what travels and what stays put?</summary>

Keys and values travel, one block at a time. Each GPU's queries and its three running numbers stay where they are.

</details>

<details>
<summary><b>6.</b> Find the flaw: "Ring attention takes N steps where all-gather takes one, so it must be about N times slower."</summary>

Each ring step computes on a block N times smaller, so the total work is the same. The exchange happens while the GPU is computing, so most or all of it is hidden. Measured here, the ring took about as long as gathering every key, not N times longer.

</details>

<details>
<summary><b>7.</b> Find the flaw: "With a causal mask each GPU does the same amount of attention work, as long as each holds the same number of tokens."</summary>

Tokens late in the sequence may look at far more keys than tokens early in it. With the tokens handed out in order, the last GPU does several times the work of the first. Equal token counts are not equal work.

</details>

## What to remember

- The attention score table grows with the square of the sequence length. For a long
  input it is what does not fit, whatever the size of the model.
- Context parallelism splits the sequence across GPUs. Every step that works one token
  at a time runs unchanged, and attention alone needs every key and value.
- A softmax can be computed one block at a time with a running maximum, a running
  total and a running output, with one division at the end.
- Ring attention passes keys and values round a circle. A GPU's score block is `S/N`
  by `S/N`, where the all-gather's is `S/N` by `S`.
- A causal mask gives later tokens more work. Giving each GPU tokens from both ends of
  the sequence evens it out.

These results say when the technique pays. Context parallelism adds one trip round the
ring to every attention layer, so it earns its cost only when the score table is what
does not fit. The ring saves memory, not time, and its exchange stays hidden only when
blocks are large and the links are fast, as they are on this machine. How much of the
exchange a slower network between machines would hide is not measured here.
