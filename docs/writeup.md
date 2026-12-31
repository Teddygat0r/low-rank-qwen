# Pushing Hybrids to their limits

Every time Qwen3.5-4B writes a word, it reads and rewrites 48 MiB of memory for each chat it is serving. With 256 chats, that takes up about half of the GPU's time. We shrank this memory almost 10x, to 5 MiB, and the model now generates text 1.8 times as fast, with scores on a hard math benchmark that stay within the noise of our tests.

Qwen3.5 is a *hybrid* language model: most of its layers replace standard attention with linear attention. These layers store their memory in fixed-size states, which contain far less information than their size suggests, and several recent papers use this to compress them. In this post, we explain our design, why it works without an expensive matrix decomposition, and what we tried that failed.

## Background

State space models (SSMs) and their close relative, linear attention, remember earlier tokens (words or pieces of words) in a matrix of fixed size. It is called the **state**, and we write it `S`. For each token, a layer computes three vectors (lists of numbers): a **key** `k`, the label to store something under; a **value** `v`, the thing to store; and a **query** `q`, the label to look up now. Storing a token means adding one matrix to the state, and looking something up means multiplying the state by the query:

```math
\begin{aligned}
\text{write:}\quad & S \leftarrow S + v\,k^\top \\
\text{read:}\quad & \text{output} = S\,q
\end{aligned}
```

`v kᵀ` is a multiplication table: the entry in row i and column j is `v[i]` times `k[j]`. If you write three tokens and then read, the algebra gives

```math
S\,q = v_1\,(k_1 \cdot q) + v_2\,(k_2 \cdot q) + v_3\,(k_3 \cdot q)
```

The result is a mix of the stored values, each weighted by how well its key matches the query (their dot product, `k·q`). However many tokens you write, `S` stays the same size.

There is a price. Everything lands in the same matrix, so entries with similar keys blur together. Real layers limit this in two ways: they fade old content a little at each token, and before writing they erase part of what was stored under the same key. The version in Qwen3.5, called [Gated DeltaNet](https://arxiv.org/abs/2412.06464), does both:

```math
S \leftarrow a\,\bigl(S - b\,(S\,k)\,k^\top\bigr) + b\,v\,k^\top
```

Here `a` is the fading factor, between 0 and 1, and `b` sets how strongly the token erases and writes. `S k` is what the state currently returns for this key, so the bracket takes out part of the old value. You can follow the rest of this post with only the plain sum in mind.

Qwen3.5 is a hybrid: three of every four layers use Gated DeltaNet, and the fourth is ordinary attention. The 4B model has 24 Gated DeltaNet layers. Each has 32 heads, which are independent copies of the lookup running side by side, and each head has a state of 128 x 128 numbers. That makes 768 states per chat. At 32 bits per number, they take 48 MiB.

## Why a fixed-size memory is still a problem

48 MiB is small next to the model itself. The cost comes from reading and writing it at every step. A server handles many chats together, and one step produces one token for each. With 256 chats, the GPU reads 12 GiB of states per step and writes 12 GiB back.

An H200 needs at least 6 ms to move that much data, and we measured 6.8 ms out of a 13 ms step. The calculation itself is small, so the GPU spends most of that time waiting for its own memory. Each chat has its own states, so the chats cannot share this work. To go faster, you have to move fewer bytes.

NCU profiling shows that the kernel is generally memory bound:

![Nsight Compute report for SGLang's state kernel on an H200: memory runs at 76.8% of its peak, compute at 24.2%](images/ncu-memory.png)

*State Kernel, for one Gated DeltaNet layer and 256 chats: 287 µs. Memory runs at 77% of its theoretical peak. The compute bar shows the busiest part of the processors; the arithmetic itself reaches only 7% of its peak.*

## Existing optimizations

2026 brought a run of papers on this memory traffic. Two kinds of optimization keep the state as a full matrix and make it cheaper to move.

When a server handles many chats, much of its time goes into reading and writing these states. [DeltaLog](https://arxiv.org/abs/2608.15533) and [ReplaySSM](https://arxiv.org/abs/2610.13778) write less often: they collect 8 to 16 tokens in a small buffer, then add them to the state in one go. The result is the same, but every token still has to read the full state.

[LeapQuant](https://arxiv.org/abs/2609.38166) goes a step further and also quantizes the state, storing each number in 8 bits instead of 32. Generally, quantization is risky for linear attention, because a state that is rounded at every token can build up error over thousands of tokens. However, with a buffer, LeapQuant rounds only once every 16 tokens, and it keeps the largest outliers in higher precision. This allows LeapQuant to achieve near-lossless performance while maintaining these states in lower precision. Lower precision also means less time for read steps, so we're able to achieve lower memory and faster inference with one trick.

However, these techniques still store all 128 x 128 entries of each state. To see why we can store far fewer, we need to look at what is inside one.

## The states are mostly empty

Look at what one token adds. With a value of (2, 1, 3) and a key of (1, 0, 2):

```math
v\,k^\top =
\begin{bmatrix} 2 \\ 1 \\ 3 \end{bmatrix}
\begin{bmatrix} 1 & 0 & 2 \end{bmatrix} =
\begin{bmatrix} 2 & 0 & 4 \\ 1 & 0 & 2 \\ 3 & 0 & 6 \end{bmatrix}
```

All rows are multiples of the key. The table has 9 entries, but the 6 numbers in `v` and `k` describe it completely. At 128 x 128, 256 numbers describe a table of 16,384.

A matrix like this has **rank** 1. The rank of a matrix is the smallest number of such tables you need to add up to get it. We will call each of them a **direction**: one key pattern, and the value the state returns for it. A matrix of rank 16 can be stored as 16 key patterns and 16 values, placed side by side in two thin matrices:

![A 128 x 128 matrix S equals a tall 128 x 16 matrix L times a flat 16 x 128 matrix R transposed, drawn to scale](images/low-rank-shapes.png)

That is a quarter of the numbers. You can also read from this form without rebuilding `S`: multiply `q` by `Rᵀ`, then the result by `L`.

A chat has thousands of tokens and each adds a table, so in principle a state can need all 128 directions. In practice it stays far from that. Old writes fade, and many tokens write along directions the state already holds. The directions also differ in size, and most are tiny. We measure size by **energy**, the sum of the squared entries. On ordinary text, a typical state in Qwen3.5-4B has 95% of its energy in 3 of its 128 directions, and the best 16 directions hold 99.3% on average.

Nazari and Rusch [described this low rank](https://arxiv.org/abs/2602.04852) in DeltaNet and Gated DeltaNet models in early 2026, and removed about half of the key and query channels with little damage. It suggests a plan: keep the strongest directions in `L` and `R`, drop the rest, and never store the full matrix.

Several papers follow this plan. [SPARE](https://arxiv.org/abs/2611.07552) computes one set of directions per head in advance and uses it for every chat. [SinkState](https://arxiv.org/abs/2611.14246), [FastRebase](https://arxiv.org/abs/2612.28739) and [ReBasis](https://arxiv.org/abs/2612.27979) give each chat its own directions and update them while it runs. They differ in how often they update and in how they decide what to drop. Our design belongs to the second group.

## Our design

We store almost every state in low rank form `L Rᵀ` at int8, and never build its full matrix while generating. (The 89 most demanding of the 768 states stay full-size; more on them below.) Three things happen:

1. **Read:** each token reads the state through `L` and `R`.
2. **Append:** each token adds one column to a small buffer, which stores up to 8 tokens. Each column is a rank-1 update to the state matrix.
3. **Cut:** every 8 tokens, the buffer is merged into `L` and `R`, and the weakest directions are dropped.

With this technique, the states themselves take about 1/16th of the original memory. The low rank decomposition reduces their size by 4x on average, and quantization reduces it another 4x from FP32 down to int8. That would be 3 MiB per chat; the buffer and some higher-precision numbers bring the total to 5.0 MiB, almost 10x less than the original 48. Like DeltaLog, ReplaySSM and LeapQuant, we also use the buffer to reduce the number of write operations over a sequence.

### Every token is a rank-1 update

Every token can only update the state with rank 1. The Gated DeltaNet formula from above looks more complicated, but you can rearrange it into

```math
S \leftarrow a\,S + w\,k^\top \qquad \text{with} \quad w = b\,(v - a\,S\,k)
```

Fading only scales the state. Erasing and writing use the same key, so together they are a single table, `w kᵀ`. The full-size update rewrites 16,384 numbers per state to add something that 256 numbers describe.

With thin matrices, the same update is one more column on each side:

```math
a\,L\,R^\top + w\,k^\top = \begin{bmatrix} a\,L & w \end{bmatrix} \begin{bmatrix} R & k \end{bmatrix}^\top
```

This is not an approximation. Nothing old has to be rewritten either: `w` and `k` go into the buffer, and the fading factors are kept as one running total. A read adds up both parts (fading left out here):

```math
S\,q = \underbrace{L\,(R^\top q)}_{\text{low-rank state}} + \underbrace{w_1\,(k_1 \cdot q) + w_2\,(k_2 \cdot q) + \cdots}_{\text{buffer}}
```

The buffer is the idea of DeltaLog and ReplaySSM, and SinkState and FastRebase use one with low-rank states too. The difference from the first two is that the part we read for every token is now small as well.

The catch is that each token can raise the rank by 1. After 8 tokens, a state of rank 16 has 24 columns, and we have to get back to 16.

![Three stages: 16 columns and an empty buffer, one more column per token, and after 8 tokens a cut from 24 columns back to 16](images/buffer.png)

### Cutting without an SVD

The textbook way to reduce a matrix to low rank form is a **singular value decomposition** (SVD). It rewrites a matrix as directions at right angles to each other, sorted by strength. However, this operation is too expensive to perform while generating: when we tried an SVD after every token, it took 5.9 ms per layer with 256 chats, against 0.32 ms for SGLang's whole state update.

We don't need all the directions in perfect order, though. Because each token adds only one column, there are just 24 to choose from, and we only need 16 columns that hold nearly everything the 24 held:

1. **Measure overlaps.** Compute the dot products between all columns of `L`, and the same for `R`. These two 24 x 24 tables are enough to decide what to keep, so the long columns can wait until the end.
2. **Pick 16 good columns.** Take the one that holds the most, subtract what it covers from the rest, and repeat. This is Gaussian elimination, the method for solving equations by hand.
3. **Sharpen the choice.** Multiplying by the state stretches strong directions more than weak ones, so doing it to our 16 columns turns them towards the strongest directions. This is called subspace iteration. Rank 16 needs one round, and the smaller ranks get a few more.
4. **Write the result.** Mix the 24 old columns into 16 new ones, with the columns of `R` at right angles and of length 1.

The number of steps is fixed, and all of them are small matrix products or eliminations. Each state is handled by one group of 32 GPU threads, without waiting for any other state. We wrote this as hand-tuned kernels (programs that run on the GPU) in CUDA.

We had low-rank states per chat, updated at every token, running before we found [ReBasis](https://arxiv.org/abs/2612.27979), which published the same core idea before us. Our own first rule for what to drop lost points on long answers (see [What did not work](#what-did-not-work)). ReBasis finds the single weakest direction and drops it after each token, and our first version that held up on long answers followed that rule. The cut above is our own, and does the same job for 8 tokens at once.

### Not every state needs the same rank

Rank 16 is more than enough for most states, but far too little for a few. This chart shows how much energy a state loses when we keep only its strongest directions:

![Energy lost against rank: at rank 16 the typical state loses 0.2%, one in ten loses 2.4% or more, one in a hundred 10.4% or more](images/lost-energy.png)

*Qwen3.5-4B, 768 states, each averaged over 128 texts of 2,048 tokens. At rank 16 the typical state loses 0.2% of its energy, and the worst 1% lose more than 10%.*

With rank 16 everywhere, a quarter of the states caused 86% of the error. So each of the 768 states gets its own size: rank 4, 8 or 16, or the full matrix. The total memory stays that of rank 16 everywhere. On the 4B, 238 states get rank 4, 177 get rank 8, 264 get rank 16, and 89 stay full-size.

The obvious way to choose is by lost energy, and it gained nothing. A state can lose energy that no later token looks up, and another can lose very little and still change the output. So we measure the output: how far does the model's next-token prediction move if this state has an error? Gradients, the tool that training uses, estimate this with one backward pass through the model per calibration text (sample text used only for measuring). It is done once per model.

We tested this on HMMT, a high-school math competition with hard problems, where the model may write up to 81,920 tokens per answer. Uneven ranks scored 4.0 ± 3.1 points above rank 16 everywhere in the same memory. (Here and below, ± is a 95% interval, comparing the same problems.) SinkState and FastRebase also use uneven ranks, set by the size of the state's own directions. As far as we know, choosing the ranks of a live state by their effect on the output is new.

### Down to 8 bits

Finally, `L`, `R` and the buffer are stored as 8-bit integers. An 8-bit integer has only 256 possible values, so each group of 32 numbers shares a scale that stretches those values over the range the group needs. The strongest direction of each state, where rounding would hurt most, stays in 16 bits. This takes a chat from 9 MiB in 16 bits, buffer included, to 5.0 MiB. On HMMT the two versions are level within the noise.

## Results

On Qwen3.5-4B with one H200:

| | state per chat | HMMT, correct of 132 (two runs) | tokens/s, 32 chats | tokens/s, 256 chats |
|---|---:|---:|---:|---:|
| SGLang as shipped, 32-bit states | 48 MiB | 84 / 84 | 7,205 | 19,550 |
| SGLang, 16-bit states, FlashInfer kernel | 24 MiB | 63 / 67 | 8,059 | 25,746 |
| LeapQuant, 8-bit states | 20 MiB | 83 / 83 | 8,105 | 29,393 |
| **ours** | **5.0 MiB** | 82 / 81 | **9,064** | **36,028** |

Be careful with the second row. Storing the *uncompressed* states in 16 bits takes one server flag, and on GSM8K it looks free: 92.0% against 92.2%. On HMMT it loses 14.9 ± 8.8 points across the 4B and 9B, with about three times as many unfinished answers. The 27B, run once this way, loses 9.5 ± 8.1. We suspect the repeated rounding of the whole state at every token, though we have not proved it. If you serve one of these models with 16-bit states, test it on long answers.

The 9B has the same state size, and on it the original solves 93 / 91 of 132 and ours 94 / 92. Over all our HMMT runs of this design, the difference from the original is -1.2 ± 2.9 points on the 4B (including runs in 16 bits, and runs where the model guesses several tokens ahead) and +0.6 ± 3.7 on the 9B.

### Long prompts

HMMT has short questions and long answers. For the opposite case we ran four tasks of [RULER](https://arxiv.org/abs/2404.06654) on the 4B, which hide facts in a long text or ask what occurs most often in it. Each score covers 200 questions:

| | original, 32k tokens | ours, 32k | original, 64k tokens | ours, 64k |
|---|---:|---:|---:|---:|
| find one random key among hundreds of lookalikes | 99.5% | 99.5% | 100.0% | 100.0% |
| follow a chain of variables | 100.0% | 100.0% | 100.0% | 100.0% |
| name the 10 most common words | 100.0% | 99.8% | 99.8% | 99.8% |
| name the 3 most frequent codes | 100.0% | 99.8% | 99.7% | 99.3% |

Over all 1,600 questions, ours scores 0.09 ± 0.08 points lower. Most of its few extra misses are slightly wrong copies, such as "sustainance" for "sustenance" or "dress" for "dressing". The original is close to 100% on every task, so this shows that compressed states do not break lookups in long prompts, but not how well the model understands a long document.

### Speed

With a single chat there is little to gain: 324 tokens per second against 320. The gain grows with the number of chats, because their states cannot share any work:

![Tokens per second from 1 to 512 chats: all four are close up to 8 chats, at 512 ours reaches 41,204 and SGLang as shipped 21,082](images/speed.png)

*Prompts of 128 tokens.*

With 256 chats, state work now takes about 0.6 ms per step, down from 6.8 ms. A whole step takes about 7 ms, so most of what remains is the rest of the model.

![Time of one step with 256 chats: 12.8 ms for SGLang as shipped, 8.6 for LeapQuant and 7.1 for ours, with 6.8, 2.3 and 0.6 ms of state work](images/step-time.png)

This is what the profiler records on the GPU during one step. The 24 blue blocks of SGLang as shipped are the states of the 24 Gated DeltaNet layers. In ours they shrink to thin lines, and every 8th step ends with the cut. Everything else takes as long as before. The boxed part of each step is enlarged below it:

![Profiler timeline of one step, 12.7 ms for SGLang as shipped and 6.7 ms for ours, or 8.1 ms with the cut. Enlarged: SGLang's state kernel takes about 280 microseconds per layer, ours about 20](images/profiler.png)

*256 chats, every GPU kernel as recorded. Our state kernel is relabeled for this figure; in the code it is called `decode`. Both enlarged parts cover 650 µs: about one and a half layers in SGLang as shipped, and about four in ours.*

## What did not work

**A cheaper cut.** Our first cut, from before we knew ReBasis, turned pairs of columns against each other and overwrote the weakest one. It was fast and matched the original on GSM8K, but on HMMT it lost 11 points: the model kept checking its own work and often never finished. Small errors in the cut only show in long answers, so from then on we judged every design on HMMT.

**Lower ranks.** An average rank of 8 loses 10.0 ± 4.6 points on HMMT, even with uneven ranks. An average of 12 held up when we cut at every token, but with the 8-token buffer it solved slightly fewer coding problems than the original. That was within the noise, but it pointed the wrong way, so we kept 16.

**Weighting by what gets read.** Our cut keeps what is large in a state now, but later tokens may look up something else. Weighting each coordinate by how much later tokens use it halved the prediction error in simulation, but did not improve HMMT, so we left it out.

## Limits

- On the 4B, about 4 points more answers hit the token limit than with the original. We see no such difference on the 9B.
- The speedup shrinks with long prompts, because the attention layers take over. With 16,000-token prompts we are 1.06 times as fast as SGLang with 16-bit states.
- A model needs its own measured ranks. We ship them for the 4B, 9B and 27B, Qwen4-35B-A3B and GLM-5.3-Flash. For other Qwen3.5-type models without mixture-of-experts layers, `python -m lowrank_qwen.calibrate` measures them in 4 to 12 minutes on one H200, for sizes from 0.8B to 27B.

## Conclusion

The state of a linear attention layer looks like a full matrix, but it is built from rank-1 updates and stays close to low rank. That lets us read a small state for every token, add to it cheaply, and cut it back every 8 tokens without an SVD. On Qwen3.5-4B, this turns 48 MiB per chat into 5, and state work from half of each step into less than a tenth.

The code is at [Teddygat0r/low-rank-qwen](https://github.com/Teddygat0r/low-rank-qwen). More numbers are in the [results](results.md), and the longer story of the points we lost and found is in the [lab notes](https://github.com/Teddygat0r/low-rank-qwen/blob/685f7a8b6482b1f597f5b717ecd6345218cafcda/docs/hmmt-analysis.md).
