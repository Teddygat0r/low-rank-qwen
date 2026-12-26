# Why compressed states score lower on HMMT

HMMT is a set of 33 competition problems; each run answers every problem 4 times (132 answers), with up to 81,920 tokens per
answer. "Dense" is the model with its full states. "Every 8" and "every token" say how often a state is cut back to its few
columns. All states average 16 columns, unless it says otherwise.

**Which dense runs.** "Dense" in this text is two runs per model with SGLang 0.5.10: 81 and 81 of 132 on the 4B, 95 and 97 on the 9B.
The setups that cut every 8 tokens ran on SGLang 1.0.1, for which we got dense runs only later: 84 and 84, 93 and 91. Against those, the
setups without size 16 lose 5.7 ± 3.3 points on the 4B and 2.5 ± 3.4 on the 9B, 4.1 on average; the ones with size 16 are at -1.9 ± 3.7 and
+1.1 ± 3.6, -0.4 on average. So the loss without size 16 stands, but on the 9B it is about half of what this text says. The gaps below still
use the older runs. The drift does not depend on them. All these dense runs have float32 states. [results.md](results.md#the-default-setup-on-hmmt) has the new numbers, also for
HMMT 2025, average 20 and the 27B.

## Short answer

- **The low-rank cut is the cause.** With full-size states, the same kernels change almost nothing. Rounding our states to
  bf16 and waiting 8 tokens between cuts are not the problem. (SGLang's *uncompressed* bf16 states are another matter: they lose about 15
  points on both models, [results.md](results.md#the-default-setup-on-hmmt). This page does not study them.)
- **What it does:** a small, steady noise on every token, not rare accidents. It hardly touches sure tokens (numbers,
  copies). It moves the choice where several next words are plausible: fewer "Wait", more "So".
- **How that costs points:** the model makes the mistakes that dense also makes, more often, and finds the right answer
  later. Up to 32k tokens the scores are nearly level; the gap opens between 32k and 48k (at rank 8 it is there by 32k).
- **Where it sits:** in the states with 8 columns, mostly in layers 6 to 17 (counting only the 24 layers with such states).
  Leaving out size 16 pushes 192 more states down to 8 columns and doubles the drift.
- **What to change:** bring size 16 back. That halves the drift, and brought back 3.7 ± 2.0 points on HMMT.
- **What could come next:** the cut keeps what is *large* in a state, not what is *read later*. A fixed weight per
  coordinate, used only to choose what to keep, removes 43% to 49% of the drift on both models at the same size. With it,
  average 12 drifts less than average 16 does today. Simulated here. Built since (not in this release), average 16 did not score higher
  on HMMT: 82 and 77 of 132 on the 4B, 93 and 88 on the 9B.
- **Chats behave differently:** there the drift is 3 to 6 times larger and does come in spikes, mostly where the text
  repeats itself word for word (section 2).

Drift is measured as KL divergence per token: how far our next-word probabilities are from dense's, on texts that dense
wrote. 0 means no difference.

## 1. The answers

Points against dense, two runs per setup. ± is twice the noise from drawing other answers to the same problems; the range in
brackets also draws other problems.

| | 4B | 9B | both |
|---|---|---|---|
| every 8, sizes 4/8/full (fp32, bf16, int8: 6 runs per model) | -3.4 ± 4.0 | -5.6 ± 3.6 | **-4.5 ± 2.6** (-8.4 to -0.7) |
| every token, sizes 4/8/16/full | +5.3 | -3.0 | +1.1 (-2.8 to +5.1) |
| equal ranks 8, and average 8 | -5.1 | -12.1 | -8.6 (-13.3 to -4.4) |

A single "every 8" setup on one model is not clear of the noise; all of them together are. Rank 8 on 9B is clear by itself.

**The gap opens after 32k tokens.** Points against dense if every answer had been stopped at that length, both models:

| stopped at | 16k | 24k | 32k | 40k | 48k | 64k | 80k |
|---|---|---|---|---|---|---|---|
| every 8, sizes 4/8/full | +0.5 | -0.8 | -1.5 | -4.2 | -3.9 | -3.9 | -4.5 |
| every token, with 16 | +0.9 | -2.3 | +0.4 | +0.0 | +0.2 | +0.2 | +1.1 |
| rank 8 | -0.7 | -2.8 | -6.0 | -9.5 | -9.0 | -8.5 | -8.6 |

(± about 1.8 at 16k, 2.7 from 32k on.) The noise per token does not grow with length (section 2). Long answers belong to hard
problems, where one wrong turn is enough and there are many turns.

**Which problems:** the middle ones. Easy ones survive, and those that dense never solves cannot get worse.

**Same failures, more often.**

- Two wrong answers to one problem agree as often between dense and compressed (37%) as between two dense answers (38%).
- The right answer shows up somewhere in the text less often (4B 57% against 64%, 9B 68% against 72%). When it does show up,
  it does so at about the same place.
- I read 24 unfinished answers without knowing which setup wrote them. Every kind of failure (keeps checking a right answer,
  loses track of cases, tries numbers at random, wrong approach) also occurs in dense, and none marks the compressed ones.
- Exactly repeated lines rise a little: 1.4% for dense, 1.6% every 8, 2.2% to 2.3% at rank 8 (4B).

## 2. Where the drift sits

16 dense answers per model, the first 32,768 tokens (jobs 25368, 25369). "Another word" is how often the server's sampling
would pick a different next token.

| | 4B KL | another word | 9B KL | another word |
|---|---|---|---|---|
| every 8, sizes 4/8/full, bf16 | 0.0095 | 2.8% | 0.0069 | 2.3% |
| the same in int8 | 0.0119 | 3.1% | 0.0091 | 2.6% |
| **every 8, with size 16**, bf16 | **0.0046** | 1.9% | **0.0041** | 1.8% |
| every token, with size 16 | 0.0052 | 2.1% | 0.0046 | 1.9% |
| every token, at sizes 4/8/full | 0.0111 | 3.0% | 0.0082 | 2.5% |

- **Constant noise, not spikes.** The worst 1% of the tokens hold 17% of the drift, the worst 10% hold 64%. It is flat from
  about token 2,000 on, and does not depend on how many tokens ago the last cut was. (On HMMT texts; chats differ, see
  below.)
- **Unsure tokens.** 89% of it is on tokens where dense's first choice has less than 90%. Sure choices practically never
  flip.
- **On HMMT not copying, not arithmetic.** Numbers have 1.2 times the drift of equally unsure tokens, a number after "="
  1.35 times, repeated text 0.96 to 1.04 times, also when it repeats something more than 4,096 tokens back.
- **A tilt towards going on.** Where dense wrote "Wait", we give it 0.94 of dense's probability (± 0.014), and "So" 1.05.
  With full-size states: 1.001 ± 0.006.

**Which states** (4B, 12,288 tokens, jobs 25376 and 25377), giving groups of states their full size back:

| | KL |
|---|---|
| sizes 4/8/full | 0.0100 |
| all 270 states with 4 columns full | 0.0094 |
| **all 369 states with 8 columns full** | **0.0007** |
| layers 0-5 / 6-11 / 12-17 / 18-23 full | 0.0098 / 0.0052 / 0.0053 / 0.0090 |
| the 16 / 64 states that the rank file calls worst full | 0.0072 / 0.0050 |
| every state full, bf16 / int8 | 0.0003 / 0.0021 |

**Chats are harder than HMMT** (16 long chats, 8,192 tokens, jobs 25423, 25479, 25480; ± over the chats):

| KL, every 8, with size 16 | 4B | 9B |
|---|---|---|
| now, average 16 | 0.022 ± 0.007 | 0.024 ± 0.007 |
| weighted cut, average 16 (section 3) | 0.009 ± 0.003 | 0.009 ± 0.003 |
| weighted cut, average 12 | 0.014 ± 0.005 | 0.014 ± 0.004 |

- The worst 1% of the tokens hold two thirds of the drift. 5% of the tokens continue a piece of 8 or more tokens that stood
  in the text before, such as the chorus of a song. They hold about half of it.
- Where dense is sure of such a repeated token (more than 90%), ours prefers another one 11 times in 1,000 on 4B and 18
  times on 9B; for new text it is 0.3 and 0.6 times. The weighted cut brings 11 and 18 down to 6 and 6.
- Two or three of the 16 chats have most of these cases, so the averages are rough. Chat by chat it is clear: with the
  weighted cut every one of the 16 chats drifts less than today, on both models. The drift is 0.38 times today's at average
  16 and 0.6 times at average 12 (± 0.1).
- HMMT answers repeat themselves even more often (11% to 15% of the tokens), and there we lose nothing of the kind. So HMMT
  does not test this. A test in which the model must repeat a given text would.

## 3. What the cut throws away

Replaying all 768 states of 4B outside the model (`scripts/cut_lab.py`, job 25383, three texts of 4,096 tokens):

- **The loss is read late.** A cut to 8 columns loses 3.4% of the energy (the sum of squares). Of what the state does to the
  output, it loses 9% for the next token and 33% for tokens 65 to 512 later. What is small now can matter later.
- **An error does not grow.** Each write shrinks the error in a state (`tests/test_cut_lab.py`).
- **Every 8 is better than every token** at the same sizes, in the replay (-18%) and in the model (-14%): fewer cuts.
- **Weighting works.** Predicted KL at the sizes in use, without / with size 16:

| what the cut keeps | without 16 | with 16 |
|---|---|---|
| the most energy (now) | 0.0032 | 0.0016 |
| weighted, one number per coordinate | 0.0019 | 0.0009 |
| weighted, full matrices | 0.0017 | 0.0008 |
| weighted by the true future of this text (impossible, a bound) | 0.0008 | 0.0003 |

The replay sees each state alone and predicts 2 to 3 times too little drift. It is good for ranking the ways, not for the
level. So I also measured the weighted cut in the model:

| KL in the model, HMMT texts, 12,288 tokens, every 8 | 4B | 9B |
|---|---|---|
| sizes 4/8/full, the cut as it is | 0.0100 | 0.0070 |
| sizes 4/8/full, weighted | 0.0057 | 0.0040 |
| with size 16, the cut as it is (**today**, average 16) | **0.0047** | **0.0039** |
| with size 16, weighted | 0.0024 | 0.0020 |
| the same, sizes chosen for the weighted cut | 0.0017 | 0.0016 |
| **the same at average 12** | **0.0028** | **0.0028** |
| the same at average 10 | 0.0038 | 0.0038 |
| the same at average 8 | 0.0059 | 0.0059 |

(In fp32; jobs 25393, 25419, 25421, 25471, 25472, 25475. bf16 adds 0.0002 to 0.0005: 0.0019 on 4B at average 16, 0.0033 on 9B
at average 12. Without weights, average 12 on 4B in bf16 has 0.0075. All are ± 0.0001 to 0.0006.)

In int8 (first 4,096 tokens, so compare only within this table; jobs 25473 and 25474):

| KL, int8, every 8, with size 16 | 4B | 9B |
|---|---|---|
| **today**, average 16, the real kernels | **0.0064** | **0.0052** |
| weighted, average 16 | 0.0034 | 0.0033 |
| **weighted, average 12** | **0.0046** | **0.0047** |
| weighted, average 10 | 0.0058 | 0.0057 |
| weighted, average 12, if the pool held the weighted rows | 0.0032 | – |

So **average 12 with the weighted cut is better than average 16 today**, on both models and in both formats, with 3/4 of the
stored columns. Average 10 is about level with today. Average 8 is worse. By the line in section 5 these differences are
worth less than a point on HMMT: the gain is memory and speed, not points.

How this was simulated: around the real kernels, by scaling the rows before a cut and back after it. The int8 rounding is
simulated too; without weights it gives 0.0074 where the real int8 kernels give 0.0076 (4B, 12,288 tokens, job 25456).

Weights and sizes come from two chats and three or four texts of worked GSM8K problems, no HMMT. "Wait" goes back to 0.986 ± 0.025
of dense's probability without size 16, and 0.993 ± 0.012 with it.

The rank files can be better too: they judge a cut by the next token only (`scripts/calibrate_ranks.py`), and most of the
loss comes later. Of the 129 full states, the replay would give 55 to other states.

**The calibration texts matter.** On 9B, ten tokens of one chat hold 70% of what that chat loses, and that chat outweighs
the other texts 10 to 70 times, so ten tokens have a large say in the sizes. If every text counts the same, average 12 on 9B
drifts 0.0021 instead of 0.0028 on HMMT, and about the same on chats (0.0145 against 0.0140, ± 0.004). More calibration
texts would be the better fix.

### What the weighted cut would cost

An estimate on paper, from before it was built.

- **Stored format: the same.** The rows that a cut keeps are sums of the old rows. So the weights are needed only to choose
  the sums, and never have to be applied to the rows in the pool or taken off again.
- **Read: nothing.** It stays as it is, every token.
- **Write-back, every 8 tokens:** `fold.cu` and `fold16.cu` choose from the overlaps of all rows, `left left^T` and `right
  right^T`. They would compute these from rows times weights: one multiplication per coordinate, before the overlaps only.
  An H200 does two bf16 or f16 numbers per instruction. For rank 8 that is 64 multiplications and 8 loads per thread, about
  80 more instructions on 1,700 to 2,100, so about 5%; I would expect 5% to 12% of the write-back of low-rank states.
- **In time:** that part is 0.12 ms per token at 256 requests (4B, bf16), so 0.006 to 0.015 ms more, on 0.80 ms for read and
  write-back together. Going from average 16 to 12 saves 0.12 ms (0.80 to 0.68; int8: 0.59 to 0.52). So average 12 stays 13%
  to 15% faster in bf16 and about 9% to 10% in int8. This is the kernels only, not the whole server.
- **`cut.h` and `cut16.h` can stay.** They only see the overlaps. The rows of `right` that they return are orthonormal in
  the weighted coordinates, not in the stored ones. Nothing in the read needs that. One thing in int8 does: it assumes that
  no number of the first `right` row is above 1. That holds if the weights of the keys are scaled to be at least 1, which
  changes nothing about the choice.
- **Memory for the weights:** 256 numbers per state and layer, shared by all requests: 384 KiB for the model in bf16.
- **At the end of a prompt**, the first cut of the full state needs the weights too, once per request.
- **To check first in a kernel:** the overlaps from rows that were rounded once more to bf16. I expect no loss, but did not
  test it.
- The last row of the int8 table is another design: it stores the weighted rows, so the rounding also spares what matters.
  That takes away most of int8's own noise (0.0032, near the 0.0027 without rounding on similar texts, against 0.0046). But
  it needs multiplications of the query, the key, the output and the new row at every token.

## 4. State or text?

**Both, about half each, and not a state that has gone bad.** Dense and rank 8 (bf16, every token) each finished the same
half-written answers, cut off after 32k tokens: 37 by dense and 40 by rank 8, on five middle problems of 9B (10, 15, 19, 27,
28; jobs 25404 to 25407). A server reads such a text with full-size states, so only the text carries over.

| right in the end | finished by dense | finished by rank 8 | as the first model went on itself |
|---|---|---|---|
| text by dense | 23 of 37 | 16 of 37 | 26 of 37 |
| text by rank 8 | 16 of 40 | 13 of 40 | 11 of 40 |

- **Going on with rank 8** instead of dense, on the same text: -12 ± 9 points.
- **Starting from a text by rank 8** instead of one by dense, with the same server: -12 ± 13 points.
- **A fresh full-size state at 32k does not save rank 8:** +5 ± 9 points against how it went on by itself.

So the small errors do harm all the time: they have already cost something in the first 32k tokens, and cost as much again
after that. This fits the drift, which is no larger at token 30,000 than at token 2,000, and the replay, in which an error in
a state only shrinks. The ± is for drawing other answers to these five problems. With other problems the ranges are wide (-34
to +5 for both effects), and problem 19 alone makes much of the difference. Rank 8 was used because its loss is large enough
to split; the setups with average 16 were not tested this way.

## 5. Which change matters, and does drift predict HMMT?

KL at the same average size (4B, 12,288 tokens, every 8, bf16; jobs 25376 and 25378):

| average columns | 12 | 16 | 20 | 24 |
|---|---|---|---|---|
| sizes 4/8/full | – | 0.0100 | 0.0056 | 0.0034 |
| with size 16 | 0.0075 | 0.0047 | 0.0026 | 0.0017 |

Size 16 is worth about 5 columns on average. The weighted cut at average 16 (0.0024) is as good as the present cut at 20.

**On HMMT, size 16 brings the points back.** With it, every 8: +3.7 ± 2.0 points over the runs without it (+0.2 to +7.5 with
other problems too), and -0.8 ± 2.6 against dense. That is 8 runs with it against 12 without. (An earlier version of this
text said +5.2, from the first 4 runs.)

**Drift sorts the setups well, but does not give exact points.**

| | 4B KL | 4B points | 9B KL | 9B points |
|---|---|---|---|---|
| every 8, with 16, bf16 | 0.0045 | +0.8 | 0.0038 | -1.5 |
| every token, with 16, bf16 | 0.0051 | +5.3 | 0.0043 | -3.0 |
| every 8, with 16, int8 | 0.0076 | +0.0 | 0.0063 | -2.3 |
| average 12, every token, bf16 | 0.0087 | +2.7 | 0.0082 | -5.3 |
| equal ranks 16, every token, bf16 | 0.0092 | -0.4 | 0.0085 | -6.4 |
| every 8, sizes 4/8/full, bf16 | 0.0098 | -4.2 | 0.0067 | -6.4 |
| the same in fp32 | 0.0100 | -2.3 | 0.0069 | -4.9 |
| the same in int8 | 0.0116 | -3.8 | 0.0085 | -5.3 |
| average 8, every token, bf16 | 0.0213 | -6.8 | 0.0165 | -13.3 |
| equal ranks 8, every token, bf16 | 0.0282 | -5.7 | 0.0264 | -12.1 |

Two runs each, first 12,000 tokens. The order agrees well: rank correlation -0.89 on 4B and -0.89 on 9B. A straight line
through both models says **-4.3 ± 1.0 points per 0.01 KL**, but the setups scatter around it about 1.4 times more than their
noise explains. Use drift to choose what to run, not instead of running it.

## Ruled out

- Rounding to bf16 in our kernels (KL 0.0003). int8 adds 0.002 to 0.003.
- Cutting every 8 tokens instead of every token: that helps.
- Errors that build up over the text.
- On HMMT: failed copies, failed arithmetic, a few broken tokens, or a new kind of mistake. Not ruled out for chats.

## What would prove this wrong

- The 8 runs with size 16 could have failed the idea, and did not: they are level with dense. A setup with a drift below
  0.004 that loses 4 points or more over both models would.
- All of this rests on 33 problems. The gap itself is only just clear of the noise.

## Repeat it

`scripts/hmmt_answers.py` (section 1), `scripts/drift_where.py`, `drift_kinds.py` and `drift_repeats.py` (2), `cut_lab.py` and
`cut_lab_report.py` (3), `scripts/continue_answers.py` and `scripts/continue_report.py` (4). Tokens that a continued
answer uses for the first time after the cut-off get no presence penalty; this holds for both servers.
