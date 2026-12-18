# Expert parallelism

![In plain words: The model keeps several specialists, called experts, and a router sends each word to only a couple of them. The experts live on different GPUs, so a word travels to the GPU of its expert and the answer travels back.](../assets/callouts/10-expert-parallelism-plain-words.svg)

A model improves with more weights, and in an ordinary model every extra weight is
extra arithmetic for every token. A mixture of experts (MoE) holds several feed-forward
networks, called experts, in each layer and sends each token to only a few of them.
Expert parallelism then puts different experts on different GPUs, so that no GPU stores
them all and all of them work at once. A token whose expert is on another GPU travels
there and back in two all-to-all exchanges per layer.

The numbers on this page are measured on one machine with 8 A100 GPUs joined by
NVLink. The mixture of experts trained here holds 2.9 times
the weights of the dense model, and a token passes through
56% of them. On one GPU its training step takes
3.6 times as long as the dense model's. With one large layer
spread over 8 GPUs, the experts take 0.25 GB on each GPU in place of
2.00 GB on one, and the outputs and gradients differ from one GPU by at
most 2e-09, which is rounding. When the router favours one expert, the
layer takes 3.5 times as long.

## Skill map

This module teaches the skills below. Rate yourself on each one before you
start and again when you finish: `0` never heard of it, `3` can do it with this page open, `5` could teach it.

| | By the end you can |
|---|---|
| 1 | Say what a mixture of experts changes in a transformer layer, and what it leaves alone |
| 2 | Follow one token through the router: scores, top-k, shares, and the mix of the experts' answers |
| 3 | Count the weights a model holds and the weights one token passes through |
| 4 | Explain what the balance penalty measures and which way it pushes the router |
| 5 | Explain why a mixture of experts is slow on one GPU |
| 6 | Say what each rank holds under expert parallelism: which tokens, which experts, and which parts as full copies |
| 7 | Explain how an all-to-all differs from an all-gather, and why its backward pass is the same exchange in reverse |
| 8 | Name the five steps of an expert-parallel layer and say which two use the network |
| 9 | Work out the megabytes a GPU sends per layer from the batch, the top-k, the vector size and the number of GPUs |
| 10 | Read a table of per-GPU phase times and say where the time goes |
| 11 | Explain what an unbalanced router does to memory, to time, and to the GPUs that are not overloaded |
| 12 | Compare expert compute time with all-to-all time for a given network speed |

## Words you will meet

The table defines each term this page uses.

| Word | What it means here |
|---|---|
| **Token** | A piece of text, roughly a word. Here a token is a number from 0 to 511. |
| **Feed-forward network** | The part of a layer that works on one token at a time: a matrix that widens the token's vector, a simple curve, and a matrix that narrows it again. |
| **Dense model** | A model in which every token passes through every weight. |
| **Expert** | One feed-forward network among several in the same layer. |
| **Mixture of experts (MoE)** | A layer with several experts, of which each token uses only a few. |
| **Router** | A small matrix that gives every expert a score for a token. The token goes to the experts with the highest scores. |
| **Top-k** | Keeping the `k` highest scores. Here `k` is 2, out of 4 experts. |
| **Visit** | One token going to one expert. With `k` equal to 2, every token makes two visits. |
| **Share** | The router's weight for a chosen expert. A token's two shares add up to 1. |
| **Balance penalty** | An extra term in the loss that grows when some experts get far more visits than others. |
| **Best possible loss** | The loss of a model that knows the rules of the text exactly. No model can score lower. |
| **Rank** | One of the processes of a job. Each rank drives one GPU, so rank 3 means the process on GPU 3. |
| **Home** | The rank a token starts on, or the rank that holds an expert. |
| **All-to-all** | A collective in which every rank sends a different piece to every other rank. |
| **Dispatch and return** | The two all-to-all exchanges of a layer: visits go out to the experts, and answers come back. |
| **`B`, `N`, `k`, `d`** | Tokens in the batch, number of GPUs, experts each token visits, and numbers in a token's vector. |

## What a mixture of experts changes

A mixture of experts changes the feed-forward part of a layer and leaves attention
alone. Picture a clinic. A clinic with one doctor sends every patient to that doctor. A larger
clinic has specialists and a front desk, and the desk sends each patient to the two
specialists who suit the case. The clinic knows more in total, and a visit takes about
as long as before. Figure 1 shows the same change inside one layer of a model.

![A dense layer beside a mixture of experts](../assets/diagrams/ep-dense-moe.svg)

<sub><b>Figure 1.</b> One layer in two versions. On the left, a dense layer: every token goes through the one feed-forward network. On the right, a mixture of experts: a router sends the token to 2 of 4 experts, and their answers are mixed in the shares the router gave them. The layer on the right holds four times the feed-forward weights, and a token uses half of them.</sub>

## The router and the experts

A mixture of experts keeps attention as it is and changes only the feed-forward part.
The class `Experts` in `moe.py` replaces one feed-forward network with four experts
and a router. Each expert has the shape of the dense model's feed-forward
network. A token goes through four steps.

1. **Score:** the router is one matrix. It multiplies the token's vector and gives 4
   scores, one per expert.
2. **Choose:** `topk` keeps the 2 highest scores. The token visits those 2 experts and
   skips the other 2.
3. **Share:** a softmax over the 2 kept scores turns them into 2 shares that add up to
   1. The softmax runs over the chosen experts only, so the experts that were skipped
   get no share.
4. **Mix:** each chosen expert computes its answer, and the token's output is the first
   answer times its share plus the second answer times its share.

Take a token whose scores are 2.0, 0.1, 1.0 and -0.5. Top-2 keeps experts 0 and 2. The
softmax of 2.0 and 1.0 gives shares of about 0.73 and 0.27, so the output is
`0.73 x answer of expert 0 + 0.27 x answer of expert 2`. Experts 1 and 3 do no work for
this token.

**The risk:** the router learns by trial, and an early lead can feed itself. An expert
that gets more tokens is trained more, gives better answers, and is chosen more often.
In the worst case almost every token goes to one or two experts and the rest of the
weights are never used. This is called collapse.

**The balance penalty:** the safeguard is a term added to the loss. For each expert the
layer computes two numbers: `visits`, the fraction of this batch's visits the expert
received, and `likely`, the average probability the router gives it. The penalty is the
number of experts times the sum of `visits x likely`. It equals 1 when every expert
gets an equal fraction, and it grows as visits pile up on a few. Counting visits has no
gradient, so the push comes through `likely`: the router is told to lower its scores
for the experts that are getting the most visits. The penalty is multiplied by a small
weight, 0.01 here, so that it nudges the router without competing with the real loss.

How many weights does this layer hold, and how many does one token use?

## Weights held and weights used

A mixture of experts has two sizes, and they answer different questions. The total
number of weights says how much memory the model needs. The number a token passes
through says how much arithmetic a token costs. In a dense model the two are equal.

The function `count` in `moe.py` gives both. A token uses attention, the router and 2
of the 4 experts in every layer, so the weights it skips are 2 experts in each of the
6 layers. Each expert here is as large as the dense feed-forward network. A token
therefore does twice the feed-forward work of the dense model, in a layer that holds
four times the feed-forward weights. A design that wants the same work per token as
the dense model makes each expert half as wide.

## Made-up text with four topics

The text here is made up, so that its topics and its best possible loss are known
exactly. Think of four card games played with one deck. The cards are the same and the
rules differ: which card may follow which depends on the game. A sequence opens with a
token that names its topic, and every later token follows that topic's rule.

A rule gives each token four possible next tokens, with odds of 40, 30, 20 and 10
percent. Even a model that knows every rule cannot tell which of the four comes next.
It can only give them those odds. Its loss is then
`-(0.4 ln 0.4 + 0.3 ln 0.3 + 0.2 ln 0.2 + 0.1 ln 0.1)`, and `moe.py` computes that
value as `BEST_LOSS`. A model at that loss has learned everything there is to learn.

## Run the first notebook

[`01_mixture_of_experts_from_scratch.ipynb`](01_mixture_of_experts_from_scratch.ipynb) trains a dense model and a mixture of
experts on the made-up text, on one GPU. Its scripts are in `src/moe/`, and each one
runs from a terminal:

```bash
cd 10-expert-parallelism/src/moe
uv run python train.py dense
uv run python train.py moe
uv run python train.py moe 0
```

The table says what each script holds.

| Script | What it holds |
|---|---|
| `moe.py` | The made-up text, the dense model, and the mixture of experts with its router and balance penalty |
| `train.py` | Training for 1,500 steps, the loss on unseen text, and where the last layer's router sent each topic |

## What one GPU shows

The three runs give a small gain in loss, experts that specialise, and a large cost in
time. The table compares them: the weights each model holds, the weights one token
passes through, the loss on unseen text, and the time of one training step.

| model | weights | used per token | loss on unseen text | above the best possible | ms a step | peak GB |
|---|---|---|---|---|---|---|
| dense | 11.1 M | 11.1 M (100%) | 1.354 | 0.074 | 9.5 | 0.9 |
| MoE, with the penalty | 32.4 M | 18.2 M (56%) | 1.342 | 0.062 | 34.5 | 1.7 |
| MoE, no penalty | 32.4 M | 18.2 M (56%) | 1.342 | 0.062 | 36.2 | 1.7 |

**More weights, fewer used:** the mixture of experts holds
2.9 times the weights of the dense model. A token passes
through 56% of them, which is still
1.6 times what a token uses in the dense model,
because each expert is as large as the dense feed-forward network and a token visits
two.

**A slightly lower loss:** Figure 2 plots the training loss of the three
runs. On unseen text the dense model ends 0.074 above
the best possible loss and the mixture of experts 0.062
above it. The gain is small, because the dense model was already close. This text does
not leave much room, so the result shows that the extra weights are used and does not
show how large the gain would be on real text.

![Training loss of the three runs](../assets/results/10-expert-parallelism/01_mixture_of_experts_from_scratch-1.png)

<sub><b>Figure 2.</b> Training loss of the dense model and of the mixture of experts with and without the balance penalty, over 1,500 steps on one A100 GPU. The dashed line is the best possible loss of 1.280. All three runs approach it, and the two mixture-of-experts runs end slightly below the dense model.</sub>

**The experts specialise:** Figure 3 shows where the router of the last
layer sent the visits of each topic. A router that ignored the topic would put
25% in every cell. The measured cells run from 9% to
45%. Each topic has experts it favours and experts it mostly avoids, and
the favourites change from topic to topic. The split is a lean, not one expert per
topic. The table gives the same shares as numbers.

|  | expert 0 | expert 1 | expert 2 | expert 3 |
|---|---|---|---|---|
| topic 0 | 31% | 29% | 13% | 27% |
| topic 1 | 37% | 25% | 21% | 17% |
| topic 2 | 12% | 9% | 37% | 43% |
| topic 3 | 18% | 45% | 15% | 22% |

![Where the last layer sends the visits of each topic](../assets/results/10-expert-parallelism/01_mixture_of_experts_from_scratch-2.png)

<sub><b>Figure 3.</b> Share of each topic's visits that each expert of the last layer received, in the run with the balance penalty. Rows are topics, columns are experts, and a darker cell is a larger share. An even router would give 25% everywhere. The rows differ from that and from each other, so the router has learned to treat the topics differently.</sub>

**The penalty was not needed here:** Figure 4 compares the share of all
visits each expert received with and without the balance penalty. With the penalty the
shares run from 21% to 28%, and without it from
22% to 28%. The losses on unseen text are
1.342 and 1.342. On this text, with four equally common
topics, the router stays balanced without help. The penalty is a safeguard, and this
experiment does not show the failure it guards against.

![How evenly the last layer uses its experts](../assets/results/10-expert-parallelism/01_mixture_of_experts_from_scratch-3.png)

<sub><b>Figure 4.</b> Share of all visits each of the 4 experts of the last layer received, with the balance penalty and without it. The dashed line is an even split of 25%. Both runs stay close to it, so on this text the router did not collapse in either case.</sub>

**The cost on one GPU:** a step of the mixture of experts takes 34.5 ms and
a step of the dense model 9.5 ms, which is 3.6
times as long. The weights a token uses grew by only
1.6 times. One GPU runs the experts one after
another, and for each one it has to pick out that expert's tokens and put the answers
back in place. The experts do not depend on each other, so several GPUs could run them
at the same time.

## Experts on different GPUs

Expert parallelism gives each GPU some of the experts and some of the tokens.
Picture a clinic spread over several buildings. Every building has its own patients,
its own copy of the front desk, and a few of the specialists. The desk sends each
patient to two specialists. Some are down the corridor and some are in another
building, so a shuttle runs between the buildings, carrying patients out and their
reports back. Figure 5 shows the same arrangement for two GPUs.

![What each GPU holds under expert parallelism](../assets/diagrams/ep-layout.svg)

<sub><b>Figure 5.</b> Expert parallelism on two GPUs. Each GPU holds two of the four tokens, a copy of attention, a copy of the router and two of the four experts. The amber arrow is the all-to-all exchange that carries tokens to experts on the other GPU and brings their answers back. Nothing else in the layer uses the network.</sub>

## Where experts and tokens live

Expert parallelism splits two things across the ranks, and copies the rest. This
section lists which is which, because every later step follows from it.

- **Tokens are split:** the batch is dealt out evenly, as in data parallelism. With `B`
  tokens and `N` ranks, each rank starts with `B / N` tokens.
- **Experts are split:** the experts are dealt out in order, the same number to each
  rank. With 16 experts on 4 ranks, rank 0 holds experts 0 to 3 and rank 1 holds
  experts 4 to 7. No other rank has a copy.
- **The router is copied:** every rank holds the same router, so a rank can route its
  own tokens without asking anyone.

The function `home_of` in `ep.py` turns an expert's number into the rank that holds it.
The split of the experts is what saves memory: a rank stores `1 / N` of them. The split
is also what forces the travel. A token and the expert it chose are often on different
ranks. With the experts spread evenly over `N` ranks, a visit has about a `1 / N` chance
of staying where it is and a `1 - 1 / N` chance of leaving.

Figure 6 follows four tokens on two GPUs. Each token picks two experts, and
4 of the 8 visits pick an expert on the other GPU.
[`WALKTHROUGH.md`](WALKTHROUGH.md) has the same four tokens worked by hand, with every
score, share and expert answer written out.

![Which visits have to travel](../assets/diagrams/ep-routing.svg)

<sub><b>Figure 6.</b> The four tokens of the worked example, each with the two experts its router chose and the share of each. A blue expert box is on the token's own GPU. An amber box is on the other GPU, so that visit has to travel there and its answer has to travel back. Here 4 of the 8 visits travel.</sub>

## All-to-all

An all-to-all lets every rank send a different piece to every other rank in one
operation. Think of a class where every student has written a separate note for each
classmate. On a signal, all the notes are handed over at once. Nobody gets a copy of
everything. Each student receives only the notes addressed to them. An all-gather is
the opposite case, in which every student pins the same note to a board for all to
read.

PyTorch provides the operation as `all_to_all_single`. A rank lines up its rows in the
order of the ranks they are going to, and says how many rows go to each rank. It also
has to say how many rows it will receive from each rank. A rank cannot know that from
its own tokens, so `counts_from_everyone` in `ep.py` first shares the counts with an
all-gather.

**The backward pass:** training needs gradients to cross the same gap. A row that
travelled from rank 0 to rank 3 in the forward pass produces a gradient on rank 3, and
that gradient belongs to rank 0, where the row came from. The backward pass of an
all-to-all is therefore the same exchange run in reverse, with the two lists of counts
swapped. It is a return envelope: whatever arrived from a rank goes back to that rank.
The class `Exchange` in `ep.py` wraps the two directions as one autograd function, so
PyTorch can follow a row across ranks and back.

## The five steps of a layer

One expert-parallel layer is five steps, and only two of them use the network.
Figure 7 lays them out for two GPUs.

![The five steps of an expert-parallel layer](../assets/diagrams/ep-flow.svg)

<sub><b>Figure 7.</b> One mixture-of-experts layer under expert parallelism, as five steps on two GPUs. Route and combine run on a GPU's own tokens and use no network. Dispatch and return, in amber, are the two all-to-all exchanges. Between them the experts on both GPUs compute at the same time.</sub>

The table says what each step does and what it needs from other ranks.

| Step | What a rank does | Network |
|---|---|---|
| Route | Scores its own tokens with its copy of the router and picks 2 experts for each | Only the counts |
| Dispatch | Sends every visit to the rank that holds the chosen expert | All-to-all |
| Experts | Runs each of its experts on the visits that asked for it | None |
| Return | Sends every answer back to the rank the token lives on | All-to-all |
| Combine | Adds up each token's two answers, weighted by the router's shares | None |

In the clinic, the desk in each building writes two referrals per patient, the shuttle
takes patients to the right buildings, every specialist sees the patients who came, the
shuttle brings the reports home, and the patient's own doctor combines the two reports.
The shares never travel. They stay on the token's home rank and are used in the last
step.

## Run the second notebook

[`02_expert_parallelism_from_scratch.ipynb`](02_expert_parallelism_from_scratch.ipynb) builds the layer above and measures it.
Its scripts are in `src/ep/`, and each one runs from a terminal:

```bash
cd 10-expert-parallelism/src/ep
uv run python whole.py tiny 8
uv run python -m torch.distributed.run --nproc_per_node 8 expert_parallel.py tiny
uv run python whole.py large 8
uv run python -m torch.distributed.run --nproc_per_node 8 expert_parallel.py large
uv run python -m torch.distributed.run --nproc_per_node 8 expert_parallel.py large 3
```

The table says what each script shows.

| Script | What it shows |
|---|---|
| `ep.py` | Shared by the others: the pieces of one layer, the all-to-all exchange and its backward pass |
| `whole.py` | The layer on one GPU that holds every expert, as the reference for outputs and gradients |
| `expert_parallel.py` | The layer with the experts spread over the ranks, timed step by step, with an optional tilt of the router |

## Memory, time and megabytes

Spreading the experts leaves the answer unchanged, divides the memory they take by the
number of GPUs, and costs little time on NVLink. On the tiny layer with 8 GPUs the
outputs and gradients differ from one GPU by at most 8e-09, and on the
large layer by at most 2e-09. Both are rounding.

The large layer has 16 experts and a batch of 65,536
tokens. The first table gives, for each number of GPUs, the memory per GPU, the time of
the layer on one GPU and spread out, the time spent in the experts added over all GPUs,
and the megabytes sent.
Figure 8 plots the memory and the time.

| GPUs | experts held per GPU | peak per GPU | ms on one GPU | ms for the layer | ms in the experts, added over the GPUs | MB sent per GPU | formula | MB sent, all GPUs |
|---|---|---|---|---|---|---|---|---|
| 2 | 1.00 GB | 4.01 GB | 491 | 249 | 477 | 512 | 512 | 1,024 |
| 4 | 0.50 GB | 2.01 GB | 504 | 130 | 486 | 384 | 384 | 1,535 |
| 8 | 0.25 GB | 1.23 GB | 554 | 70 | 494 | 224 | 224 | 1,795 |

![Memory for the experts and time for the layer](../assets/results/10-expert-parallelism/02_expert_parallelism_from_scratch-2.png)

<sub><b>Figure 8.</b> Memory the experts take on one GPU (left) and time of one layer (right) as the same layer is spread over more GPUs. Each doubling of the GPUs halves the experts a GPU holds. On 8 GPUs each holds 0.25 GB of experts and the layer takes 70 ms.</sub>

**Memory:** one GPU holds 2.00 GB of experts. On 8 GPUs each holds
0.25 GB, which is `1 / N` of it. The peak falls by less, from
3.00 GB to 1.23 GB, because a peak also counts
the tokens a GPU holds and the working memory of its experts while they compute.

**Time:** on one GPU the layer takes 554 ms. On 8 GPUs it takes
70 ms, which is 7.9 times faster. The expert
time added over the GPUs is 494 ms, close to the one-GPU time, and it stays
about the same in every row. The amount of work does not change. One GPU does it in
sequence, and the spread-out GPUs do it at once.

**Megabytes:** a GPU sends about `2 x k x (B / N) x d x bytes x (1 - 1 / N)` per layer.
A rank has `B / N` tokens, each makes `k` visits, a fraction `1 - 1 / N` of them leave
the rank, and each carries `d` numbers of 4 bytes out and back. On 8 GPUs the formula
gives 224 MB, and the measured values run from 222
to 226 MB. The total over all GPUs rises with the number of
GPUs and stays below `2 x k x B x d x bytes`, which is 2,048 MB here.

The second table follows one layer on 8 GPUs step by step: the time each GPU spends
in each of the five steps, the visits it handles and the megabytes it sends.
Figure 9 stacks the five times.

|  | route ms | dispatch ms | experts ms | return ms | combine ms | visits handled | MB sent |
|---|---|---|---|---|---|---|---|
| GPU 0 | 1.1 | 1.0 | 63.2 | 3.9 | 0.7 | 17,081 | 223 |
| GPU 1 | 1.1 | 1.0 | 57.6 | 9.5 | 0.7 | 15,956 | 225 |
| GPU 2 | 1.1 | 1.0 | 59.3 | 7.8 | 0.7 | 16,097 | 226 |
| GPU 3 | 1.2 | 0.9 | 61.5 | 5.7 | 0.8 | 16,085 | 225 |
| GPU 4 | 1.1 | 1.0 | 62.0 | 5.1 | 0.7 | 16,611 | 224 |
| GPU 5 | 1.1 | 1.0 | 64.5 | 2.6 | 0.8 | 16,282 | 225 |
| GPU 6 | 1.2 | 1.0 | 63.6 | 3.4 | 0.7 | 17,194 | 222 |
| GPU 7 | 1.2 | 0.9 | 62.1 | 5.1 | 0.7 | 15,766 | 226 |

![Where each GPU spends the time of one layer](../assets/results/10-expert-parallelism/02_expert_parallelism_from_scratch-1.png)

<sub><b>Figure 9.</b> Time each of 8 GPUs spends in the five steps of one layer, with a balanced router. The dark part is expert computation and the amber parts are the two all-to-all exchanges. The experts take 88% of the time and the exchanges 9%.</sub>

The experts take 88% of the time. Dispatch and return together
take 9%, and part of that is waiting: the return is largest on
the GPUs whose experts finish first, because a GPU cannot complete the exchange until
the others are ready.

## A tilted router

Expert parallelism assumes the router spreads the visits evenly, and this section
breaks that assumption on purpose. `expert_parallel.py large 3` adds 3 to the router's
score for expert 0 on every token. Most tokens then pick expert 0 as one of their two
experts. Expert 0 lives on rank 0.

In the clinic, one specialist becomes the choice of nearly every patient. The queue
forms in one building, and the shuttle cannot bring any reports home until that
building is done.

The table compares the visits each GPU handles with the even router and with the tilted
one, and gives the peak memory, the expert time, the return time and the megabytes sent
in the tilted run. Figure 10 plots the visits and the times.

|  | visits handled, even | visits handled, tilted | peak GB, tilted | experts ms, tilted | return ms, tilted | MB sent, tilted |
|---|---|---|---|---|---|---|
| GPU 0 | 17,081 | 66,495 | 5.6 | 240 | 1 | 126 |
| GPU 1 | 15,956 | 9,036 | 0.9 | 34 | 209 | 238 |
| GPU 2 | 16,097 | 8,926 | 0.9 | 33 | 209 | 240 |
| GPU 3 | 16,085 | 9,084 | 0.9 | 33 | 209 | 238 |
| GPU 4 | 16,611 | 9,481 | 0.9 | 35 | 207 | 237 |
| GPU 5 | 16,282 | 9,308 | 0.9 | 35 | 208 | 238 |
| GPU 6 | 17,194 | 9,955 | 0.9 | 37 | 206 | 236 |
| GPU 7 | 15,766 | 8,787 | 0.9 | 33 | 209 | 240 |

![Visits handled and time per GPU with a tilted router](../assets/results/10-expert-parallelism/02_expert_parallelism_from_scratch-3.png)

<sub><b>Figure 10.</b> Visits each of 8 GPUs handles with an even and a tilted router (left), and the expert and return times of the tilted run (right). GPU 0 holds the favoured expert and handles 7.3 times the visits of a typical other GPU. The others finish their experts early and spend about 209 ms in the return, waiting for it.</sub>

GPU 0 handles 7.3 times the visits of a typical other GPU. Its peak memory
is 5.6 GB against about 0.9 GB on the others. The
other GPUs finish their experts early and then spend about 209 ms in the
return. That time is waiting, because the return is one all-to-all and cannot finish
until GPU 0 has its answers ready. The layer takes 246 ms with the
tilted router and 70 ms with the even one, although the total work is
the same. On one GPU an uneven router wastes weights. Under expert parallelism it also
wastes GPUs, which is the reason a mixture of experts is trained with a balance
penalty.

## What it costs between machines

Every measurement above ran inside one machine, where NVLink joins the GPUs. This
section is a calculation, not a measurement. It asks what happens to the balance
between computing and travelling when the experts sit on different machines, joined by
a slower link.

The calculation takes a layer the size of one in Mixtral 8x7B, a published mixture of
experts: 8 experts, 2 visits per token, vectors of 4,096 numbers, expert matrices of
4,096 by 14,336, and numbers stored in 2 bytes. The batch is 1,024 tokens on 8 GPUs,
one expert each. Three formulas give the three quantities.

| Quantity | Formula | Why |
|---|---|---|
| Expert work on one GPU | `(B x k / E) x 4 x d x d_ff` operations | A GPU with one of `E` experts receives `B x k / E` visits. Each visit passes through two matrices of `d x d_ff` weights, at two operations per weight. |
| Data in the two exchanges | `2 x k x B x d x bytes` | Every token makes `k` visits of `d` numbers, out and back. This is the upper limit, reached when every visit leaves its rank. |
| Time | Work divided by the GPU's operations per second, and data divided by the link's bytes per second | A time is an amount divided by a rate. |

The second table fills in the numbers. It assumes a GPU that performs 989 trillion
operations a second at its peak, an InfiniBand link between machines that carries 25 GB
a second, and NVLink at 600 GB a second.

| Quantity | Calculated, not measured |
|---|---|
| Experts held per GPU | 235 MB |
| All experts on one GPU | 1.88 GB |
| Data in the two exchanges | 33.6 MB |
| Experts compute | 0.06 ms |
| All-to-all over InfiniBand | 1.34 ms |
| All-to-all over NVLink | 0.06 ms |

Figure 11 draws the three times. In this calculation the experts finish in a small
fraction of a millisecond. Over InfiniBand the two exchanges take many times longer, so
the layer spends most of its time on the network. Over NVLink the exchanges take about
as long as the computing.

![Expert compute time against all-to-all time](../assets/diagrams/ep-ratio.svg)

<sub><b>Figure 11.</b> Calculated times for one layer the size of Mixtral 8x7B's, with 1,024 tokens on 8 GPUs: the experts computing, the all-to-all over InfiniBand, and the all-to-all over NVLink. These are estimates from the formulas, not measurements. On the slower link the exchange takes many times longer than the computing it serves.</sub>

The calculation is rough, and two of its assumptions push in the same direction. A GPU
does not reach its peak rate on real work, so the experts take longer than the estimate
says. The whole layer's data is also charged to a single link, while every GPU has its
own link and sends about `1 / N` of the data over it, so the exchange takes less time
than the estimate says. Both make the network look worse than it is. The direction of
the result still holds: the work per token is fixed by `k`, the data per token is fixed
by `k` and `d`, and a link 24 times slower makes the exchange 24 times longer while the
experts take the same time.

The measurement above differs from this calculation in a way that matters. The measured
layer had a batch 64 times larger on experts of a similar size, so every
GPU had far more work per exchange, and the exchanges were a small part of the time.
Small batches on a slow link are where expert parallelism loses. The usual answer is to
keep the experts of a layer inside one machine, on its fastest links, and to use the
slower links between machines for something that crosses them less often.

## Test yourself

Answer each question aloud or on paper before you open it. If you cannot answer
one, read the section it comes from again.

<details>
<summary><b>1.</b> A layer has 8 experts and each token visits 2 of them. Each expert is as large as the feed-forward network of a dense layer. Compared with the dense layer, how many times the feed-forward weights does the layer hold, and how many times the feed-forward work does a token do?</summary>

It holds 8 times the weights, and a token does 2 times the work, because it passes through 2 experts. The other 6 experts cost that token nothing.

</details>

<details>
<summary><b>2.</b> A token's router scores are 0.2, 3.0, 3.0 and 1.5. Which experts does it visit with top-2, and what are its shares?</summary>

It visits experts 1 and 2. Their scores are equal, so the softmax over the two gives each a share of 0.5. Expert 3's score of 1.5 does not enter the softmax, because the softmax runs over the chosen experts only.

</details>

<details>
<summary><b>3.</b> Find the flaw: "The mixture of experts has about three times the weights of the dense model, so a training step does about three times the arithmetic."</summary>

A token passes through only 2 of the 4 experts in each layer, so the arithmetic per token grows by much less than three times. The step measured here was several times slower for a different reason: one GPU ran the experts one after another and sorted the tokens between them.

</details>

<details>
<summary><b>4.</b> Find the flaw: "The run without the balance penalty stayed balanced, so the penalty is useless and can be removed from any mixture of experts."</summary>

The result holds for this text, with four equally common topics and a short run. It says nothing about other text. The penalty guards against a router that sends almost everything to one or two experts, and this experiment never produced that failure, so it could not test the cure.

</details>

<details>
<summary><b>5.</b> How does an all-to-all differ from an all-gather?</summary>

In an all-gather every rank sends the same piece to everyone, and every rank ends up with all the pieces. In an all-to-all every rank sends a different piece to each rank, and a rank receives only what was addressed to it.

</details>

<details>
<summary><b>6.</b> Which of the five steps of a layer use the network, and what crosses in each?</summary>

Dispatch and return. In the dispatch, each visit's token vector goes to the rank that holds the chosen expert. In the return, the expert's answer goes back to the token's home rank. Route, experts and combine run on what a rank already holds. Routing only shares the counts of rows.

</details>

<details>
<summary><b>7.</b> A batch of 8,000 tokens runs on 4 GPUs. Each token visits 2 experts and is a vector of 1,000 numbers of 4 bytes. About how many bytes does one GPU send per layer?</summary>

2 x k x (B/N) x d x bytes x (1 - 1/N) = 2 x 2 x 2,000 x 1,000 x 4 x 0.75, which is 24 million bytes, or about 24 MB. The factor 0.75 is the fraction of visits that leave the rank when the experts are spread evenly over 4 ranks.

</details>

<details>
<summary><b>8.</b> The router sends most tokens to an expert on rank 0. Rank 2 finishes its experts early. What does rank 2 do next, and what does the timing of its return step show?</summary>

It waits. The return is one all-to-all, and it cannot finish until rank 0 has its answers ready. Rank 2's return time is long, and nearly all of it is waiting, not sending.

</details>

<details>
<summary><b>9.</b> Find the flaw: "With 8 GPUs every GPU holds one eighth of the experts, so expert parallelism always makes a layer about 8 times faster."</summary>

That holds only when the router spreads the visits evenly and the exchange is cheap. With a tilted router the layer runs at the pace of the busiest GPU, and the others wait. Over a slow link between machines the two all-to-all exchanges can take longer than the experts do.

</details>

## What to remember

- A mixture of experts replaces the feed-forward network of a layer with several
  experts and a router. Here it held 2.9 times the weights
  of the dense model, and a token used 56% of them.
- On the made-up text it reached a slightly lower loss than the dense model, and its
  experts leaned towards different topics. The router stayed balanced with and without
  the balance penalty.
- On one GPU its step took 3.6 times as long as the dense
  model's, because one GPU runs the experts one after another.
- Expert parallelism spreads the experts over the GPUs. A layer is route, dispatch,
  experts, return and combine, and the dispatch and the return are all-to-all
  exchanges. On 8 GPUs each held 0.25 GB of experts in place of
  2.00 GB, with the same outputs and gradients to within rounding.
- With a tilted router the layer took 3.5 times as long,
  because every GPU waited for the one that held the favoured expert.

These results say where the technique fits. Expert parallelism applies only to a
mixture of experts, and it works when the router is balanced and the link is fast
compared with the work each exchange serves. The first is a matter of training. The
second is a matter of placement: inside one machine the exchanges were a small part of
the time here, and the calculation for a slower link between machines says they can
come to dominate. That calculation is an estimate, and how this layer behaves across
machines is not measured here.
