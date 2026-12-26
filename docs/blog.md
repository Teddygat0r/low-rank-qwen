# Shrinking the memory of a hybrid language model almost 10x

Qwen3.5-4B, a language model with 4 billion parameters, carries 48 MiB of working memory for every chat it serves, and it reads and rewrites all of it for each token (word or piece of a word) it generates. We got that down to 5 MiB. With 256 chats at once, the model now writes 1.8 times as many tokens per second as it does in SGLang, the open-source server we build on. On long competition math problems we measure no loss in correct answers beyond the noise of the test.

The first version we built scored 74% on a grade-school math test where the original model scores 92%. A later one passed our short tests and then fell apart on long answers. This post builds up the background from scratch, then covers the versions that failed and the design we kept.

## How a model remembers

A language model writes one token at a time. To choose the next one, it needs information about the tokens before it, so each layer of the model keeps some memory of them.

You can think of that memory as a lookup table. For each token, a layer computes three lists of numbers, called vectors:

- a **key** `k`, the label to store something under,
- a **value** `v`, the thing to store,
- a **query** `q`, the label to look up now.

A lookup compares the query with each stored key. The comparison is a dot product: multiply the two vectors entry by entry and add up the results. Similar vectors give a large number, and unrelated ones give a number near zero. The answer is a mix of the stored values, in which better matches count for more.

Ordinary attention, the mechanism in a standard transformer, keeps each key and value in a list. The list grows with the conversation, and each new token has to read through all of it.

State space models (SSMs) and their close relative, linear attention, keep a matrix of fixed size instead. It is called the **state**, and we write it `S`. Storing a token means adding one matrix to it, and looking something up means multiplying it by the query:

```
write:  S = S + v kᵀ
read:   output = S q
```

`v kᵀ` is a multiplication table: the entry in row i and column j is `v[i]` times `k[j]`. If you write three tokens and then read, the algebra gives

```
S q = v1 (k1·q) + v2 (k2·q) + v3 (k3·q)
```

That is the lookup from above, with each value weighted by how well its key matches the query. The sum in `S` has absorbed the list. After ten thousand tokens it takes the same space as after ten.

There is a price. Everything lands in the same matrix, so entries with similar keys blur together. Real layers limit this in two ways: they fade old content a little at each token, and before writing they erase part of what was stored under the same key. The version in Qwen3.5, called [Gated DeltaNet](https://arxiv.org/abs/2412.06464), does both:

```
S = a · (S − b · (S k) kᵀ) + b · v kᵀ
```

Here `a` is the fading factor, between 0 and 1, and `b` sets how strongly the token erases and writes. `S k` is what the state currently returns for this key, so the bracket takes out part of the old value. You can follow the rest of this post with only the plain sum in mind.

Qwen3.5 is a hybrid: three of every four layers use Gated DeltaNet, and the fourth is ordinary attention. The 4B model has 24 Gated DeltaNet layers. Each has 32 heads, which are independent copies of the lookup running side by side, and each head has a state of 128 x 128 numbers. That makes 768 states per chat. At 32 bits per number, they take 48 MiB.

## Why a fixed-size memory is still a problem

48 MiB is small next to the model itself. The cost comes from touching it at every step. A server handles many chats together, and one step produces one token for each. With 256 chats, the GPU reads 12 GiB of states per step and writes 12 GiB back.

An H200, the GPU we used, needs at least 6 ms to move that much data, and we measured 6.8 ms out of a 13 ms step. The calculation itself is small, so the GPU spends most of that time waiting for its own memory. Each chat has its own states, so the chats cannot share this work. To go faster, you have to move fewer bytes.

## The states are mostly empty

Look at what one token adds. With a value of (2, 1, 3) and a key of (1, 0, 2):

```
         k =  1  0  2
v = 2         2  0  4
    1         1  0  2
    3         3  0  6
```

All rows are multiples of the key. The table has 9 entries, but the 6 numbers in `v` and `k` describe it completely. At 128 x 128, 256 numbers describe a table of 16,384.

A matrix like this has **rank** 1. The rank of a matrix is the smallest number of such tables you need to add up to get it. We will call each of them a **direction**: one key pattern, and the value the state returns for it. A matrix of rank 16 can be stored as 16 key patterns and 16 values, placed side by side in two thin matrices:

```
S (128 x 128)  =  L (128 x 16)  ·  Rᵀ (16 x 128)
16,384 numbers    values: 2,048    key patterns: 2,048
```

That is a quarter of the numbers. You can also read from this form without rebuilding `S`: multiply `q` by `Rᵀ`, then the result by `L`.

A chat has thousands of tokens and each adds a table, so in principle a state can need all 128 directions. In practice it stays far from that. Old writes fade, and many tokens write along directions the state already holds. The directions also differ in size, and most are tiny. We measure size by **energy**, the sum of the squared entries. On ordinary text, a typical state in Qwen3.5-4B has 95% of its energy in 3 of its 128 directions, and the best 16 directions hold 99.3% on average.

Nazari and Rusch [described this low rank](https://arxiv.org/abs/2602.04852) in DeltaNet and Gated DeltaNet models in early 2026, and removed about half of the key and query channels with little damage. It suggests a plan: keep the strongest directions in `L` and `R`, drop the rest, and never store the full matrix.

## What others have done

2026 brought a run of papers on this memory traffic. They take three routes.

**Write less often.** [DeltaLog](https://arxiv.org/abs/2608.15533) and [ReplaySSM](https://arxiv.org/abs/2610.13778) collect recent tokens in a small buffer and update the big state only when the buffer is full. Reads combine the old state with the buffer, so the result is the same as before. The full state still has to be read for each token.

**Use smaller numbers.** [LeapQuant](https://arxiv.org/abs/2609.38166) stores each number in 8 bits instead of 32. It also buffers, so it rounds once per window of tokens, and it keeps the largest outliers in higher precision.

**Store fewer directions.** [SPARE](https://arxiv.org/abs/2611.07552) computes one set of directions per head in advance and projects every chat onto it. [SinkState](https://arxiv.org/abs/2611.14246), [FastRebase](https://arxiv.org/abs/2612.28739) and [ReBasis](https://arxiv.org/abs/2612.27979) give each chat its own directions and update them while it runs. They differ in how often they update and in how they decide what to drop.

Our final design borrows from all three routes.

## Attempt 1: one set of directions for everyone

We started by reproducing SPARE on Qwen3.5-4B. You run the model over sample text (calibration text), record its states, and find the 16 directions that capture the most energy on average. While serving, you keep only what falls along those directions.

The appeal is simplicity, since the state becomes a smaller matrix and the existing GPU code still works. Speed and memory came out as the paper says. Accuracy did not:

| | state per chat | GSM8K | GSM8K with reasoning |
|---|---:|---:|---:|
| original model | 48 MiB | 92.2% | 81.7% |
| fixed directions, rank 64 | 24 MiB | 91.4% | 72.6% |
| fixed directions, rank 32 | 12 MiB | 84.2% | 56.8% |
| fixed directions, rank 16 | 6 MiB | 73.6% | 23.4% |

(GSM8K is a set of grade-school math problems. We used 1,000 of them. With reasoning, the model writes out a long chain of thought before it answers. Those runs have a limit of 4,096 tokens, which costs the original model points too.)

SPARE's authors tested other models on tasks with short answers, which may explain why they saw no loss at a 4x smaller state.

A state's *own* best 16 directions keep 99.3% of its energy, but one shared set of 16 keeps 85.5%. Each state is low-rank along directions that depend on the text, and they move as the text goes on. In a later test over 100,000 tokens, half of a typical head's 16 strongest directions had been replaced after 512 tokens.

## Attempt 2: directions that follow the chat

We then gave each chat its own `L` and `R` and updated them at every token. Writing is easy in this form: the new token's key pattern and value become, in effect, one more column in `R` and `L`. But then there are 17 directions where there is room for 16, and one has to go. Do this badly and the errors add up over thousands of tokens.

The columns as stored are a poor guide to which one. One strong direction can be spread over several columns, so even the weakest-looking column may hold part of it. The textbook answer is a singular value decomposition (SVD). It rewrites the same matrix as directions at right angles to each other, sorted by strength, so you can drop the weakest and lose as little as possible. It scored 92.5% on GSM8K, level with the original. It also took about 19 times as long as the full-size update it was meant to replace.

We tried two cheaper rules:

- **Greedy** overwrites the weakest stored column if the new direction is stronger. It skips the rewriting, so it sometimes drops too much.
- **Rotate** first turns pairs of columns against each other, one round per token. Over 15 tokens each column meets every other, and the columns drift towards the state's true strongest directions. It is an SVD spread out over time.

Each fits into a single kernel (a program that runs on the GPU) that ran 3 to 8 times as fast as SGLang's full-size one at 256 chats. With `rotate`, rank 8 scored 91.6% on GSM8K and 84.8% with reasoning. The fixed directions had managed 73.6% and 23.4% in the same 6 MiB. Decoding ran 1.67 times as fast as the original at 256 chats.

After building this we found ReBasis, which had published the same core idea before us: a low-rank state per chat, updated at every token. Its rule for dropping directions was more careful than ours, and its authors had tested on much longer answers.

## The test that broke it

HMMT is a high-school math competition with hard problems. We let the model write up to 81,920 tokens per answer, 20 times our earlier limit, and ran the 4B and the 9B.

`rotate` lost 11 points at rank 16 and about 40 at rank 8. The text still read well. The model kept checking its own work and never finished: at rank 16, between 38 and 57 of 132 answers hit the token limit, against 12 to 22 for the original.

We then rebuilt the ReBasis rule from the paper, since its authors had released no code we could find. It finds the weakest direction almost exactly with inverse iteration, a short calculation that starts from a guess and sharpens it with each round. Then it rotates that direction into a column of its own and drops the column. In the same server, rank 16 came out 2.4 ± 3.5 points below the original. (Here and below, ± is a 95% interval, comparing the same problems.)

We dropped our own rule and kept theirs. GSM8K had shown no difference between the two, and from then on we judged every design on HMMT.

### Making it work in 16 bits

The paper keeps `L` and `R` in 32-bit numbers. We wanted 16-bit ones (bfloat16) to halve the memory again. Switching the format alone broke the rule: on a set of long chats, 248 of 12,288 states ended in NaN ("not a number", what a computer returns when a calculation has broken down).

The rule relies on the columns of `R` staying at right angles with length 1. As long as they do, the size of a column of `L` tells you how strong its direction is. Rounding bends them a little at every token, and the errors feed on each other. Our fix repairs one column per token, taking the columns in turn. With it no state broke on the same chats, and the results stayed as close to the original model as with 32-bit numbers.

## Uneven ranks

Rank 16 for all states was close to the original, with some loss left. We ran the original model over 100,000 tokens and tracked how much of each state a rank-16 copy would miss. A quarter of the states caused 86% of the error.

We therefore let ranks vary. Each of the 768 states gets rank 4, 8 or 16, or stays full-size, and the total memory equals rank 16 everywhere.

Choosing by lost energy, the obvious criterion, gained nothing. A state can lose energy that no later token looks up, and another can lose very little and still change the output. So we measured the output: for each state and each rank, how far does the model's next-token prediction move? Trying each combination would take far too long. Instead we used gradients, the same tool that training uses: one backward pass through the model per calibration text estimates how sensitive the output is to an error in each state. By that measure, ten states, all in the first six Gated DeltaNet layers, accounted for 75% of the predicted damage.

Ranks chosen this way scored 4.0 ± 3.1 points above rank 16 everywhere on HMMT, in the same 6 MiB, and 1.6 ± 3.1 above the original model. We read the second number as a tie, since a compressed state contains nothing the full one lacks. SinkState and FastRebase also use uneven ranks, set by the size of the state's own directions. As far as we know, choosing the ranks of a live state by their effect on the output is new.

## Writing back every 8 tokens

So far we had cut each state back to its rank after each token. Next we borrowed the buffer from the first route above. New keys and values wait in a short list, and a read adds up what `L` and `R` return and what the list returns. Every 8 tokens we fold the list into `L` and `R` and cut the state back to its rank. For ranks averaging 16, throughput at 256 chats rose from 28,116 to 30,612 tokens per second.

It also cost 3 to 5 points on HMMT, in 32-bit, 16-bit and 8-bit numbers alike.

We traced the loss to a shortcut in our kernel. It works on the stored columns plus the 8 buffered tokens, padded to a power of two. Rank 8 fits into 16 rows. Rank 16 needs 24, which pads to 32 and takes about three times as long. To keep the kernel fast we had removed rank 16 from the menu, leaving 4, 8 and full size. That pushed 192 more states down to rank 8, and it doubled the drift, our measure of how far the next-token probabilities move from the original's. Waiting 8 tokens between cuts *reduced* drift when the ranks stayed the same, because the state gets cut less often.

We rewrote the kernels in CUDA, NVIDIA's own GPU language, instead of the higher-level Triton. In CUDA, rank 16 costs at most 1.5% of the decoding speed, so we put it back. The runs with rank 16 score 3.7 ± 2.3 points above the runs without, and level with the original.

We also looked for rare accidents behind the lost points, such as a miscopied number. On HMMT we found a small, steady noise on every token, mostly where the model was choosing between several plausible next words. It wrote "Wait" a little less often and "So" a little more. The compressed model made the same kinds of mistakes as the original, more often.

## Down to 8 bits

The last step stores `L`, `R` and the buffer as 8-bit integers. An 8-bit integer has only 256 possible values, so each group of 32 numbers shares a scale that stretches those values over the range the group needs. The strongest direction of each state, where rounding would hurt most, stays in higher precision. This takes a chat from 9 MiB, buffer included, to 5.0 MiB. It adds some drift and at most 3% speed. On HMMT the 8-bit and 16-bit versions are level within the noise.

## Where we ended up

The final setup has five parts:

1. Each chat stores its states as two thin matrices, `S = L Rᵀ`, which follow the text.
2. ReBasis's rule decides which directions to drop.
3. Each state gets rank 4, 8, 16 or full size, averaging 16, chosen by its effect on the model's output.
4. New tokens wait in a buffer and are folded in every 8 tokens.
5. Matrices and buffer are stored in 8 bits, with CUDA kernels written for this layout.

On Qwen3.5-4B with one H200:

| | state per chat | HMMT, correct of 132 (two runs) | tokens/s, 32 chats | tokens/s, 256 chats |
|---|---:|---:|---:|---:|
| SGLang as shipped, 32-bit states | 48 MiB | 84 / 84 | 7,204 | 19,373 |
| SGLang, 16-bit states | 24 MiB | 63 / 67 | 8,115 | 25,803 |
| LeapQuant, 8-bit states | 20 MiB | 83 / 83 | 8,115 | 29,340 |
| **ours** | **5.0 MiB** | 84 / 78 | **9,193** | **35,713** |

The 9B has the same state size, and on it the original solves 93 / 91 of 132 and ours 94 / 92. With a single chat there is little to gain: 330 tokens per second against 320.

Over all our HMMT runs of this design, the difference from the original is -1.2 ± 2.9 points on the 4B (including runs in 16 bits, and runs where the model guesses several tokens ahead) and +0.6 ± 3.7 on the 9B. State work now takes about 0.6 ms of a 7 ms step, so most of what remains is the rest of the model.

Be careful with the second row. Storing the *uncompressed* states in 16 bits takes one server flag, and on GSM8K it looks free: 92.0% against 92.2%. On HMMT it loses 14.9 ± 8.8 points across the 4B and 9B, with about three times as many unfinished answers. The 27B, run once this way, loses 9.5 ± 8.1. We suspect the repeated rounding of the whole state at every token, though we have not proved it. If you serve one of these models with 16-bit states, test it on long answers.

## What did not work

**Lower ranks.** An average of 8 loses 10.0 ± 4.6 points on HMMT, and uneven ranks do not rescue it. An average of 12 held up when we cut at every token. With the 8-token buffer it solved fewer coding problems than the original on LiveCodeBench, by 3.4 ± 4.2 points in the 8-bit version. That is within the noise, but it points the wrong way, and we kept 16.

**Weighting by what gets read.** Our cut keeps what is large in a state now, and later tokens may look up something else. We weighted each coordinate by how much later tokens use it, which halved the drift in simulation. When we built it at an average rank of 16, it scored 1.5 ± 3.9 points below the simpler cut. The same weights might still make an average of 12 usable, since its simulated drift is lower than that of our current setup. We have not run HMMT on that yet.

**Measuring the ranks again.** When we repeated the calibration on the 4B, a single position in one text made up 99% of the estimate, and the resulting ranks were worse than rank 16 everywhere on math. Averaging the texts geometrically fixed that. In the final setup, though, the new ranks scored within noise of the old ones on HMMT (+0.9 ± 4.1), so we kept the ranks we had tested most.

## Limits

- Our tests cannot rule out a loss of a few points. HMMT 2026 has 33 problems, and two runs of the same setup can differ by several answers.
- On the 4B, about 4 points more answers hit the token limit than with the original. We see no such difference on the 9B.
- The compressed model is worse at repeating long passages word for word. Where a chat repeats earlier text and the original is over 90% sure of the next token, ours prefers a different one 11 times in 1,000 on the 4B and 18 on the 9B.
- The speedup shrinks with long prompts, because the attention layers take over. With 16,000-token prompts we are 1.06 times as fast as SGLang with 16-bit states.
- Larger models gain less, since the states are a smaller part of their work. On the 27B, two HMMT runs gave 109 / 108 correct of 132, against 112 / 111 for the original. Over the 4B, 9B, 27B and Qwen4-35B-A3B together, ours is 1.7 ± 2.9 points lower, so a small loss is possible.
- A model needs its own measured ranks. We ship them for the 4B and 9B. For other Qwen3.5-type models without mixture-of-experts layers, `python -m lowrank_qwen.calibrate` measures them in 4 to 12 minutes on one H200, for sizes from 0.8B to 27B.
- The kernels are written for the H100 and H200. We have only tested them on an H200.

The code is at [Teddygat0r/low-rank-qwen](https://github.com/Teddygat0r/low-rank-qwen). In it, `docs/results.md` has the full set of experiments, and `docs/hmmt-analysis.md` has the longer story of the points we lost and found.
