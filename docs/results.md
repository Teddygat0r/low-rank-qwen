# Results

Every experiment of this repository, with how it was measured. The [README](../README.md) has the short version.

The recurrent state of **Qwen3.5-4B** is compressed in two ways:

1. **One fixed basis**, following SPARE ([arXiv 2611.07552](https://arxiv.org/abs/2611.07552)):
   a reproduction of the paper on this model.
2. **Per-request factors**: a low-rank state whose basis follows each request, with no
   calibration and no SVD while decoding. This is our follow-up, and it is the one that works.

Qwen3.5-4B is a hybrid model: 24 of its 32 layers are Gated DeltaNet (GDN) layers, a kind of
linear attention that keeps a fixed-size memory instead of a growing key-value cache. Each
GDN layer has 32 heads, and each head keeps a 128 x 128 state matrix, so one request carries
24 x 32 x 128 x 128 float32 values = **48 MiB** of recurrent state. SPARE shrinks the key
side of every state from 128 to a small rank `r` by projecting keys and queries onto a basis
that is computed once, offline, by PCA of recorded states.

The question behind the repository: how far can the rank go, in particular does rank 16
work without the paper's extra machinery?

## Short answer

All numbers are from 2026-12-21 to 2026-12-26: GSM8K = first 1000 test problems, MMLU = 500
random test questions, one H200 per run.

**A fixed basis does not get this model to rank 16. A basis that follows each request does,
and it needs no SVD while decoding. For very long answers it has to drop the weakest direction
almost exactly, as ReBasis does; our own cheaper rule fails there. Giving every state the rank it needs,
16 on average, closes what gap was left to the dense model.**

**The setup to use on the 4B and 9B, which `python -m lowrank_qwen.serve` starts: `adaptive-u16-int8-w8-r16` with our
CUDA kernels** (uneven ranks, average 16, int8, cut back every 8 tokens). It takes 5.0 MiB per request instead of 48. We see no loss
against dense that is larger than chance on HMMT (9B, two years: +0.6 ± 3.7 points; 4B, one year: -1.2 ± 2.9), LiveCodeBench (9B:
0.0 ± 3.7) and GSM8K (4B: 91.9% to 93.3% in several runs, dense 91.9% to 92.2%; 9B: 94.6% against 95.2%). These tests cannot rule out a
loss of a few points. With 128 prompt tokens and 256 requests it serves 1.84x the tokens of SGLang as shipped, 1.38x of SGLang with bf16
states and FlashInfer's kernel, and 1.20x of LeapQuant with the same attention kernel. The lead shrinks with long prompts. On the 4B
about 4 points more HMMT answers stay unfinished than with dense float32 states:
[accuracy](#the-default-setup-on-hmmt), [speed](#other-engines-small-batches-and-long-prompts).

**Dense bf16 states are fast, but not a safe choice for these models**: on HMMT they lose 14.9 ± 8.8 points against dense float32, on the 4B
and on the 9B alike, with almost three times as many unfinished answers. GSM8K does not show it (next table).
[Details](#the-default-setup-on-hmmt).

| state | per request | GSM8K | GSM8K, reasoning mode | decode speed at batch 256 |
|---|---:|---:|---:|---:|
| dense | 48 MiB | 92.2% | 81.7% | 1.00x |
| dense, bf16 | 24 MiB | 92.0% | 77.9% | 1.22x |
| fixed basis, rank 32 | 12 MiB | 84.2% | 56.8% | 1.32x |
| fixed basis, rank 16 | 6 MiB | 73.6% | 23.4% | 1.45x |
| per-request, rank 16 | 12 MiB | 92.9% | 85.7% | 1.43x |
| per-request, rank 8 | 6 MiB | 91.6% | 84.8% | 1.67x |
| per-request, rank 16, bf16 | 6 MiB | 92.5% | 84.7% | 1.54x |
| per-request, rank 8, bf16 | 3 MiB | 91.5% | 85.3% | 1.68x |
| per-request, uneven ranks (16 on average), `weakest`, bf16 | 6 MiB | 92.1% | not run | 1.42x |

(The other per-request rows use the `rotate` rule; states are float32 unless marked bf16. Reasoning mode
samples its tokens; these are the first of two runs each, and single runs for bf16, see
[Per-request low-rank state](#per-request-low-rank-state).)

Per-request state (our follow-up):

- **On answers of up to 4,096 tokens it keeps dense accuracy at 4x and at 8x smaller state.**
  Rank 8 per request uses the same 6 MiB as a fixed rank-16 basis and scores 91.6% instead of
  73.6% on GSM8K, and 84.8% instead of 23.4% in reasoning mode.
- **On answers of up to 81,920 tokens our `rotate` rule fails and ReBasis's rule holds.** On HMMT
  2026, `rotate` loses 11 to 13 points at rank 16 and far more at rank 8, because many answers never
  end. Our rebuild of ReBasis's rule in the same server loses 2 to 3 points at rank 16 and 7 at rank 8:
  [details](#very-long-answers-hmmt). In our formats this rule is called `weakest`. **Use it for long reasoning**; it is the default.
- **ReBasis's rule also works in bfloat16, with a repair step we added.** Rank 16 then takes 6 MiB per
  request, 8x less than dense, and scores 2.4 ± 3.5 points below dense on HMMT (4B and 9B together).
  Rank 8 takes 3 MiB but loses 8.9 ± 4.9 points, mostly because of the rank and not of bfloat16.
- **Uneven ranks give the best result we have: 1.6 ± 3.1 points above dense on HMMT in the same 6 MiB**, 4.0 ±
  3.1 above rank 16 everywhere. Each state gets a rank by how much its error changes the model's output,
  and the most demanding ones stay dense. An average of 12 (4.5 MiB) is level with dense as well (+0.1 ± 4.3); at
  3 MiB uneven ranks do not help: [details](#uneven-ranks). Both also hold up on code (LiveCodeBench, 9B).
- **No SVD per token.** An exact SVD after every token works (92.5%) but costs about 19 times
  the dense state update. Two cheap rules replace it: overwrite the weakest stored direction
  (`greedy`), optionally after one round of pairwise rotations (`rotate`). Both run as one
  fused kernel that is 3 to 8 times faster than SGLang's dense kernel at batch 256.
- **It holds up in long chats.** Over 49 turns and 10,000 to 14,000 tokens, rank 16 matches
  dense if the server re-reads the chat every turn, and loses about 1 point if the compressed
  state itself is kept between turns. A fixed rank-16 basis loses 30 points on the math.
- **The factors can be stored in bfloat16**, which halves the state again (16x at rank 8) without
  a measurable loss next to float32 on answers of up to 4,096 tokens. It needs a repair step, or the
  state can break down on long texts: [details](#storing-the-factors-in-bfloat16).
- **In the same server, on Qwen3.5-4B, 27B and 35B-A3B, the bf16 states are faster than LeapQuant**
  (rank 16 by 3 to 10%, rank 8 by 8 to 20%) and smaller. Both beat our rebuilds of SinkState and
  FastRebase, which released no code: [comparison](#compared-with-sinkstate-fastrebase-and-leapquant).
- **The idea is not new.** ReBasis ([arXiv 2612.27979](https://arxiv.org/abs/2612.27979), December
  2026) published the same core idea: it also keeps a fixed-rank basis per request and updates it on every token.
- **One compression per prompt remains**, at the end of prefill. It is a short Gram-Schmidt
  iteration over all layers in one call and takes 0.3 ms for a single prompt.

Fixed basis (the SPARE reproduction):

- **Rank 16 does not work out of the box.** GSM8K falls from 92.2% (dense) to 73.6%, MMLU from
  71.6% to 54.8%. With the model's reasoning mode on, GSM8K falls from 81.7% to 23.4%.
- **The paper's "4x smaller state at no cost" does not carry over to this model.** At 4x
  (rank 32) GSM8K loses 8 points and MMLU 8 points. Only 2x (rank 64) is close to dense on
  short answers (91.4% / 69.8%), and even that loses 9 points in reasoning mode.
- **The paper's tricks are not what is missing.** Its heterogeneous rank allocation (SPARE-H)
  is slightly *worse* than giving every head the same rank, and state PCA is only modestly
  better than the simpler input PCA.
- **Why:** each state is very low-rank on its own (a typical head needs 3 of its 128
  dimensions for 95% of its energy; its own best rank-16 approximation keeps 99.3%), but the
  subspace it occupies changes with the text. One fixed rank-16 basis keeps only 85.5% on
  held-out text.
- **What does help a fixed basis:** calibrating on in-domain text (73.6% -> 82.2% on GSM8K at
  rank 16), and a different rank allocation that spends rank where the fixed basis loses the
  most (rank 32: 84.2% -> 88.1%; rank 16: 73.6% -> 78.7%). The last third of the layers can be
  cut to rank 16 for free; the damage comes from the first two thirds.
- **The efficiency side does reproduce:** state memory shrinks exactly by 128 / rank, and
  decode throughput at batch 256 goes up 1.32x (rank 32) and 1.45x (rank 16).

## Versions

This release runs on SGLang 1.0.1. It was used for everything under [SGLang 1.0](#sglang-10) (which includes the CUDA kernels, the
default setup and the other engines), the later LiveCodeBench runs, the CUDA kernels on the 27B, Qwen4, Kimi Linear and guessing ahead.

**All other results below were measured with the versions before that** (SGLang 0.5.10.post1, torch 2.9.1 for CUDA 12.8,
transformers 5.3.0, driver 570.x), which are pinned up to commit `1613891`.

**HMMT has two sets of dense runs, one per SGLang version.** With 0.5.10 dense solves 81 and 81 of 132 problems on the 4B and 95 and 97 on
the 9B (HMMT 2026), with 1.0.1 it solves 84 and 84, and 93 and 91. That is within chance (-0.4 ± 3.3 points), but large enough to make a
setup look worse or better. So every setup is compared with the dense runs of its own version, unless the text says otherwise.

### SGLang 1.0

SGLang 1.0 can buffer the state updates and write the dense states only every few tokens
(`--enable-linear-replayssm`, 16 tokens unless set). The buffer itself loses nothing, which makes it the baseline to beat in speed. Decode
speed of Qwen3.5-4B on one H200, tokens per second, one run each:

| | state per request | batch 32 | batch 128 | batch 256 | GSM8K |
|---|---:|---:|---:|---:|---:|
| dense | 48 MiB | 7173 | 15749 | 18997 | 91.9% |
| dense, bf16 | 24 MiB | 7913 | 19400 | 24297 | |
| dense, buffered | 48 MiB + buffer | 6818 | 17307 | 21769 | |
| dense, bf16, buffered | 24 MiB + buffer | 7209 | 19241 | 25319 | |
| uneven, average 16, `weakest`, bf16 | 6 MiB | 7100 | 20516 | 28116 | 92.8% |
| uneven, average 12, `weakest`, bf16 | 4.5 MiB | 7253 | 21142 | 29087 | 92.5% |
| the same, cut back every 8 tokens (`-w8`) | 7.5 MiB | 8539 | 23587 | 30993 | 92.1% |
| the same, cut back every 16 tokens (`-w16`) | 10.5 MiB | 8341 | 22445 | 28823 | 92.5% |
| uneven, average 16, cut back every 8 tokens (`adaptive-u16-bf16-w8`) | 9 MiB | 8483 | 23306 | 30612 | 91.0% |
| the same with FastRebase's update (`adaptive-u12-fastrebase-bf16-w8`) | 7.5 MiB | **8603** | **23817** | 31404 | 92.1% |
| the same with FastRebase's update, every 16 tokens | 10.5 MiB | 8546 | 23898 | **31531** | 91.8% |
| LeapQuant | 20 MiB used, 54 reserved | 8149 | 21998 | 28737 | 92.2% |
| SinkState (our rebuild) | | 7460 | 18107 | 22857 | 92.1% |
| FastRebase (our rebuild) | | 7358 | 17892 | 22444 | 92.9% |

- At batch 256 uneven ranks are 1.48x and 1.53x as fast as dense, as before, and 1.11x and 1.15x as fast as the
  best dense setup. At batch 32 plain dense bf16 is faster than both; only `-w8` and `-w16` beat it.
- 16 tokens is the best buffer length for SGLang's own method. At batch 256 in bf16 it reaches 25157 with 8
  tokens, 23839 with 32 and 20395 with 64.

### Cutting back every few tokens

SGLang's buffer works for low-rank states too. A token then only reads the stored factors and the buffered tokens
and appends itself; that is exact. Every 4, 8 or 16 tokens a *fold* adds the buffer to the factors and cuts them back
to their rank (`sglang_adaptive/delayed.py`). Milliseconds per token for the 24 layers of the 4B, uneven ranks,
average 12, bf16 (`scripts/delay_speed.py`):

| batch | every token | every 4 | every 8 | every 16 |
|---|---:|---:|---:|---:|
| 32 | 0.92 | 0.37 | **0.34** | 0.43 |
| 128 | 1.45 | 0.95 | **0.87** | 1.13 |
| 256 | 2.26 | 1.72 | **1.57** | 2.09 |

- **8 tokens is the best choice.** A fold works on rank + period rows, padded to a power of two, and 32 rows cost
  about 3 times as much as 16. So in these Triton kernels the ranks to choose from are 4, 8 and dense up to 8 tokens, without 16.
  **That loses 4.5 points on HMMT.** The CUDA kernels below have rank 16 as well, and with it nothing measurable is lost.
- With rank 16 everywhere it does not pay at 4 or 8 tokens (0.6x and 0.9x at batch 256); 16 tokens give 1.24x.
- A fold loses 0.01% of the state in float32 and 0.1% in bf16 on top of the best possible cut, on average over the
  random states of `tests/test_delayed.py`.
- Greedy decoding on the server picks the same token as the PyTorch reference 99.2% of the time.
- A dense state is updated by 8 GPU programs per token. They may only read tokens of earlier steps: the first of them
  may have stored this one already. The test caught this as rare errors of up to 5 times the state.

**LiveCodeBench** (the 131 problems and settings of [the section below](#code-livecodebench), Qwen3.5-9B, SGLang 1.0.1,
"/" separates two runs with other random seeds):

| | per request | solved |
|---|---:|---:|
| dense | 48 MiB | 82 / 90 |
| uneven, average 16, every 8 tokens | 9 MiB | 86 |
| uneven, average 12, every 8 tokens | 7.5 MiB | 79 / 80 |
| uneven, average 12, every 16 tokens | 10.5 MiB | 87 / 87 |
| LeapQuant | 20 MiB | 82 |

- **Average 12 every 8 tokens solves fewer problems than any other format.** Two dense runs differ by 8 problems, so
  one run says little.

### Kernels in CUDA, int8 and rank 16

`sglang_adaptive/cuda/` holds the same two kernels in plain CUDA, for H100 and H200. `lowrank_qwen.serve` turns them on by itself, the
scripts in `slurm/` with `LOWRANK_QWEN_CUDA=decode,fold`; they replace the Triton ones for low-rank states with a buffer. Milliseconds per token for the 24 layers of the 4B, writing back included:

| requests at once | MiB per request | 1 | 8 | 32 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| average 16, bf16 | 9.0 | 0.065 | 0.089 | 0.158 | 0.428 | 0.759 | 1.419 |
| **the same with rank 16** (`-r16`) | 9.0 | 0.065 | 0.091 | 0.162 | 0.443 | 0.787 | 1.475 |
| average 16, int8 | 5.0 | 0.068 | 0.078 | 0.124 | 0.308 | 0.525 | 0.960 |
| **the same with rank 16** (`-r16`) | 5.0 | 0.069 | 0.081 | 0.130 | 0.324 | 0.555 | 1.040 |

(`scripts/buffer_speed.py`. The server results on this page used the kernels before the last change, which were 1 to 10% slower and compute
the same bit for bit. [What limits them](#what-limits-the-kernels).)

- **"With rank 16" adds a size to choose from**; the memory stays the same. On the 4B, 768 states get rank 4 / 8 / 16 / dense in
  the numbers 238 / 177 / 264 / 89 instead of 270 / 369 / - / 129. In the server it costs at most 1.5% of the decode speed and about 5%
  of the prompt speed at 128 prompt tokens.
- **Rare bad cuts, fixed.** When keys nearly repeat and a token wipes out most of a state, the cut could divide rounding errors by
  rounding errors. In a bf16 stress test 61 of 18.2 million cuts lost over 30% more than Triton's; now none does, at the same speed. Real HMMT
  text had none in 94 million cuts before the fix either, so it does not explain any score below.

#### Rank 16 is needed when cutting every 8 tokens

HMMT 2026, problems solved of 132, two runs per model, SGLang 1.0.1 except for the last two rows. The difference from dense is in points,
paired by problem. "Unfinished" is how many of the 528 answers reached the limit of 81,920 tokens:

| average 16, cut every 8 tokens | 4B | 9B | against dense, both | unfinished |
|---|---:|---:|---:|---:|
| dense | 84, 84 | 93, 91 | | 86 |
| **int8, with rank 16** | 84, 78 | 94, 92 | **-0.8 ± 3.9** | 92 |
| **bf16, with rank 16** | 85, 79 | 93, 95 | **0.0 ± 3.5** | 87 |
| int8, without | 74, 78 | 88, 90 | -4.2 ± 4.0 | 113 |
| bf16, without | 77, 74 | 84, 91 | -4.9 ± 3.3 | 109 |
| float32, without | 76, 80 | 90, 89 | -3.2 ± 2.8 | 101 |
| *dense, SGLang 0.5.10* | 81, 81 | 95, 97 | | 69 |
| *bf16, cut every token, with rank 16, SGLang 0.5.10* | 89, 87 | 91, 93 | +1.1 ± 2.4 against the row above | 89 |

- **The eight runs with rank 16 score 3.7 ± 2.3 points above the twelve without.** Together they are 0.4 ± 3.2 points below dense, so a
  loss of up to about 4 points cannot be ruled out. They reach the token limit about as often as dense (+0.7 ± 3.3 points);
  with more runs the 4B does so more often ([next section](#the-default-setup-on-hmmt)).
- An earlier version of this page compared all rows with the older dense runs. That made every setup look 3.0 points worse on the 9B
  and 2.3 points better on the 4B.
- **The number format of our states is not the cause**: float32 loses as well, and int8 and bf16 are level. (*Uncompressed* bf16 states do lose,
  see the next section.)
- **The low-rank cut is.** Leaving out rank 16 doubles the drift from dense (KL divergence on the 4B's HMMT text: 0.0102 against
  0.0050 in bf16, 0.0127 against 0.0086 in int8). It is a small, steady error of every token, not a rare accident:
  [hmmt-analysis.md](hmmt-analysis.md).
- **A cut with less drift exists, but does not score higher.** Ours keeps what is large now, not what later tokens read. With fixed weights per coordinate that
  account for this, average 12 drifts less than average 16 does today, in simulation: 0.0028 against 0.0047 on the 4B and against 0.0039 on the 9B.
  We have since tried it in CUDA kernels at average 16 (int8, not in this release). On HMMT 2026 it solves 82 and 77 of 132 on the 4B and 93
  and 88 on the 9B: 1.5 ± 3.9 points *below* the present cut.
- **Average 12 is not enough here**: in int8 with rank 16 its drift is 0.0119, about that of the setups that lose. On LiveCodeBench it
  solved 83 and 79 of 131 (-3.4 ± 4.2); HMMT was not run.

#### The default setup on HMMT

Average 16 and average 20, both in int8 with rank 16, cut every 8 tokens, on our CUDA kernels. HMMT 2026 has 33 problems and HMMT 2025 has 30,
each answered 4 times per run, with up to 81,920 tokens per answer. All runs, dense too, use SGLang 1.0.1. Commas separate runs:

| | answers per run | dense, float32 | dense, bf16 | average 16 | average 20 |
|---|---:|---:|---:|---:|---:|
| 9B, HMMT 2026: solved | 132 | 93, 91 | **73, 72** | 94, 92 | 95, 96 |
| unfinished | | 20, 20 | **55, 56** | 17, 21 | 21, 21 |
| 9B, HMMT 2025: solved | 120 | 96, 95 | not run | 95, 97 | 95, 98 |
| unfinished | | 11, 15 | | 16, 18 | 17, 16 |
| 4B, HMMT 2026: solved | 132 | 84, 84 | **65, 64** | 84, 78, 82, 81 | 86, 83, 88, 86 |
| unfinished | | 18, 28 | **65, 62** | 27, 27, 24, 29 | 28, 35, 26, 30 |
| 27B, HMMT 2026: solved | 132 | 112, 111 | **99** | 109, 108 | not run |
| unfinished | | 7, 8 | **30** | 11, 11 | |
| Qwen4-35B-A3B, HMMT 2026: solved | 132 | 118, 109 | 111, 105 (FlashInfer) | 109, 110 | not run |
| unfinished | | 9, 12 | 13, 15 | 14, 13 | |

Dense bf16 is SGLang's own Triton kernel; with FlashInfer's kernel the 4B solves 63 and 67, with 63 and 60 unfinished. With MTP the dense
float32 4B solves 85 and 84, with 18 and 24 unfinished ([spec-dec.md](spec-dec.md#hmmt-and-livecodebench)). These two runs also count as dense
float32 for the 4B below, which makes four.

LeapQuant (int8 states of full size, its authors' kernels) solves 83 and 83 on the 4B, with 23 and 22 unfinished, and 92 and 93 on
the 9B, with 19 and 20 unfinished (HMMT 2026, SGLang 1.0.1).

Points against dense float32, paired by problem, with a 95% interval:

| | problems | solved | unfinished |
|---|---:|---:|---:|
| **dense bf16**, 4B | 33 | **-15.0 ± 8.0** | **+31.4 ± 10.2** |
| **dense bf16**, 9B | 33 | **-14.8 ± 10.2** | **+26.9 ± 12.3** |
| **dense bf16**, both models | 33 | **-14.9 ± 8.8** | **+29.2 ± 11.0** |
| **dense bf16**, 27B (one run) | 33 | **-9.5 ± 8.1** | **+17.0 ± 10.6** |
| dense bf16, Qwen4-35B-A3B | 33 | -4.2 ± 5.8 | +2.7 ± 4.3 |
| LeapQuant, 4B | 33 | -0.9 ± 2.9 | +0.4 ± 2.9 |
| LeapQuant, 9B | 33 | +0.4 ± 3.2 | -0.4 ± 3.4 |
| LeapQuant, both models | 33 | -0.3 ± 2.5 | +0.0 ± 1.7 |
| average 16, 4B: int8, bf16, and int8 with MTP and 12 rows | 33 | -1.2 ± 2.9 | +4.0 ± 3.4 |
| average 16, 9B, both years | 63 | +0.6 ± 3.7 | +1.2 ± 4.4 |
| average 16, 27B | 33 | -2.3 ± 5.3 | +2.7 ± 4.0 |
| average 16, Qwen4-35B-A3B | 33 | -3.0 ± 4.4 | +2.3 ± 2.6 |
| **average 16 (int8), all four models** | 33 | **-1.7 ± 2.9** | **+1.8 ± 2.7** |
| average 20, 4B | 33 | +1.1 ± 2.8 | +5.9 ± 3.8 |
| average 20, 9B, both years | 63 | +1.8 ± 3.1 | +1.8 ± 3.2 |
| *average 20 against average 16 (int8), both models* | 33 | +2.7 ± 3.5 | +1.8 ± 4.0 |

"Both models" and "all four models" are HMMT 2026. The differences of the models are averaged for every problem first, since all answer the
same 33. All four models: two int8 runs without MTP and two dense float32 runs each. The last two runs of the 4B came later, with the
faster prompts, and are not in these differences; with them all four models give -1.7 ± 2.6 and +1.8 ± 2.5.

- **Ours solves as many problems as dense float32**, as far as these tests can tell. They cannot rule out a loss of a few points: about 3 on the
  9B, 4 on the 4B and 7 on the 27B and Qwen4. Over all four models it solves 784 of 1,056 against 802, which is within chance, but a loss of
  1 or 2 points would look just like this.
- **On the 4B about 4 points more answers stay unfinished.** That is small, but more than chance. Average 20 does not remove it. On the 9B we
  measure no difference.
- **Average 20 is not measurably better** (`--state adaptive-u20-int8-w8-r16`, 5.8 MiB per request). It only drifts less from
  dense: 0.0026 instead of 0.0047 on the 4B in bf16 ([hmmt-analysis.md](hmmt-analysis.md), section 5).
- **Dense bf16 loses about 15 points on the 4B and 9B and about 10 on the 27B, and GSM8K does not show it** (92.0% against 92.2% on the 4B). The likely reason is that the
  whole state is rounded at every token, over tens of thousands of tokens; with MTP it is rounded less often, about every 3.5 tokens, and loses
  less (4B: 75 and 69 solved). We have not proved this. On Qwen4 no loss is
  certain; its answers are less than half as long (21,000 tokens against 47,000 on the 4B). Other servers were not tested.

Memory of the recurrent states per request, in MiB:

| | dense, float32 | dense, bf16 | average 16 |
|---|---:|---:|---:|
| Qwen3.5-4B and 9B | 48 | 24 | 5.0 (int8) |
| Qwen3.5-27B | 144 | 72 | 14.9 (int8) |
| Qwen4-35B-A3B | 60 | 30 | 6.2 (int8) |
| Kimi Linear 48B | 40 | 20 | 8.1 (bf16) |

GSM8K, 1,000 problems, greedy: the 4B solves 919 to 933 in eight runs with the default of `lowrank_qwen.serve`, 924 on average, and 921 to 926
in earlier runs of the same setup (dense: 919, 922 and 922). Recording decode steps up to 256 or 512 requests makes no difference: 919,
919, 924 and 929 against 920, 924, 927 and 933 (jobs 25801, 25827; 25819, 25826). The 9B solves 946, dense 952, one run each (-0.6 ± 0.8 points, paired by problem). Qwen4 solves 966 (dense bf16 968) and Kimi Linear in bf16 920 (dense 916). With MTP and 12 rows the 4B solves 924,
929 and 923 (jobs 25847, 25850). GSM8K only shows big problems.

#### Are the tokens drawn as they should be?

`scripts/sampling_check.py` tests a server token by token, without waiting for right or wrong answers. It reads saved HMMT answers with the
uncompressed model of Hugging Face and works out, for every token, the probabilities that the server should have drawn it from. Then it compares
how likely the drawn tokens were with how likely they should be on average. The gap is 0 if the server draws exactly as it should, and
grows as its states go wrong. Here on the 4B, in thousandths (of the log-probability per token), lower is better, ± 95% over the answers:

| | answers | whole answers | tokens 4k to 16k | beyond 49k |
|---|---:|---:|---:|---:|
| dense, float32 | 96 | 3.8 ± 0.6 | 4.6 ± 1.0 | 3.5 ± 1.0 |
| dense, float32, MTP | 62 | 4.0 ± 0.5 | 4.2 ± 1.1 | 3.5 ± 1.3 |
| **dense, bf16** | 33 | **33.4 ± 3.5** | **21.0 ± 3.0** | **44.0 ± 7.2** |
| dense, bf16, MTP | 33 | 20.9 ± 1.8 | 13.6 ± 3.0 | 29.2 ± 2.8 |
| ours, int8 | 65 | 15.1 ± 1.5 | 14.8 ± 1.7 | 16.3 ± 2.9 |
| ours, int8, MTP, 8 rows | 132 | 18.4 ± 1.0 | 16.4 ± 1.4 | 20.7 ± 1.9 |
| ours, int8, MTP, 12 rows | 66 | 14.8 ± 1.5 | 13.7 ± 1.6 | not measured |

- **Ours has a small, steady error; the one of dense bf16 is larger and grows along the answer.**
- Float32 is not at 0 either, probably because the server and Hugging Face do not round alike.
- The answers with 12 rows were cut off at 49,152 tokens. Up to there ours without MTP has 14.8 ± 1.5 as well, and 8 rows 17.7 ± 0.9.

### The other methods with a better kernel

The clean-ups of SinkState and FastRebase can use the same trick, small Gram matrices instead of whole rows, and
bf16. Milliseconds per token for the 24 layers of the 4B at batch 256 (`scripts/buffer_speed.py`), with the share
that is not writing back in brackets:

| | every 4 | every 8 | every 16 |
|---|---:|---:|---:|
| ours (`weakest`), average 12, bf16 | 1.66 (0.67) | 1.51 (0.76) | 2.14 (0.87) |
| **FastRebase's update at our ranks, bf16** | 1.59 | 1.38 | **1.34** (ranks 4, 8) or 1.38 (4, 8, 16) |
| FastRebase at its own ranks, float32 | 5.52 (1.75) | 3.92 (1.88) | 3.59 (2.16) |
| FastRebase at its own ranks, bf16 | 4.57 (1.13) | 3.16 (1.25) | 2.49 (1.44) |
| SinkState, float32 | 3.27 (1.58) | 3.52 (1.48) | 6.44 (1.67) |
| SinkState, bf16 | 2.46 (1.14) | 2.92 (1.05) | 5.24 (1.15) |
| LeapQuant | 3.20 | 2.38 | 2.09 |

(Our first rebuilds took 4.84 ms for FastRebase every 16 and 3.98 ms for SinkState every 8. SinkState chooses its
ranks as it runs; the random states here need more than real text.)

- **FastRebase's update is about 10% faster than ours**: it turns the stored directions once, where ours removes the
  weakest one per token. The ranks matter more: at its own ranks it takes twice as long.
- **It cuts less precisely.** What a fold loses on top of the best possible cut, random states, bf16, every 16 tokens:
  1.51% at rank 4, 0.44% at rank 8, 0.21% at rank 16; ours 0.06%, 0.08% and 0.11%. bf16 adds less than 0.1 points.
- Two steps of its update instead of one lose 0.39% / 0.16% / 0.14% but take 1.50 ms every 8 tokens, the same as ours.
  Starting from a mix of old and new directions changes little. Neither was kept.
- GSM8K: 92.1% (every 8) and 91.8% (every 16) in bf16, 91.0% in float32 every 16: bf16 costs nothing there.

### What limits the kernels

Milliseconds per decode step in the server, 4B, 256 chats, recorded over 32 steps (`slurm/server_profile.sbatch`):

| | state, every token | state, writing back | attention | rest of the model | step |
|---|---:|---:|---:|---:|---:|
| dense | 6.82 | | 1.21 | 4.93 | 13.04 |
| dense, bf16 | 3.81 | | 1.36 | 4.98 | 10.21 |
| dense, bf16, buffered | 2.98 | | 1.34 | 4.91 | 10.82 (GPU idle for 1.57) |
| LeapQuant | 1.66 | 0.60 | 1.37 | 4.97 | 8.64 |
| ours, `-w8` | 0.83 | 0.79 | 1.38 | 4.91 | 7.99 |
| FastRebase's update, `-w8` | 0.84 | 0.65 | 1.39 | 4.92 | 7.87 |

States that cost nothing would make a step take 6.4 ms, 25% more tokens per second than `-w8`.

Hardware counters of single kernels at batch 256 (`slurm/ncu.sbatch`, `scripts/ncu_report.py`), as shares of what the
GPU can sustain:

| kernel | flop/byte | main memory | on-chip scratch memory | arithmetic | threads wait for |
|---|---:|---:|---:|---:|---|
| dense | 1.2 | 77% | 33% | 7% | main memory |
| dense, bf16 | 2.1 | 69% | 31% | 12% | main memory |
| LeapQuant, step | 1.1 | 76% | 62% | 7% | main memory |
| LeapQuant, flush | 4.7 | 25% | 64% | 9% | mixed |
| ours, every token (`weakest` step) | 16.7 | 11% | 35% | 14% | scratch and main memory |
| `-w8`, read and append | 3.3 | 50% | 39% | 13% | main memory |
| `-w8`, fold of low-rank states | 40 | 5% | **79%** | 17% | scratch memory |
| `-w8`, fold of dense states | 4.1 | 69% | 46% | 22% | main memory |
| FastRebase's update, fold | 64 | 6% | **82%** | 32% | scratch memory |
| SinkState, clean-up | 10 | 15% | 72% | 12% | scratch memory |

- **Nothing is limited by arithmetic.** Reading states waits for main memory, so smaller numbers can still help there.
- **Folding low-rank states is limited by scratch memory**, where the matrix products exchange rows between threads.
  Smaller stored numbers would not speed it up; fewer or smaller products would.

These are the Triton kernels. The [ones in CUDA](#kernels-in-cuda-int8-and-rank-16) at average 16 with rank 16, before and after
all loads were moved to the front (Nsight Compute; reads are layers 0, 5, 12 and 20 with a half-full buffer; the share is of the
4.27 TB/s that we measured):

| | requests | before: time | main memory | after: time | main memory |
|---|---:|---:|---:|---:|---:|
| read, int8 | 256 | 95 µs | 63% | 85 µs | **70%** |
| read, int8 | 512 | 160 µs | 74% | 146 µs | **81%** |
| read, bf16 | 256 | 130 µs | 80% | 122 µs | **85%** |
| write-back, int8: ranks 4, 8, 16, dense | 256 | 188, 169, 550, 236 µs | 36, 43, 32, 81% | unchanged | |

- **The share depends on how much a launch reads.** FlashInfer's kernel (dense, fp32) reaches 94% at 256 requests, where it moves
  about 20 times as much as one of our launches, but 52% at 16 and 76% at 32. A launch costs about 3 µs on top of its bytes, and
  we need 24 short ones per token.
- **Small loads used to come too late.** Threads waited for the query, key, value and gates, hardly ever for the state. Now a
  thread starts all its loads before it calculates.
- **Now memory and arithmetic are level.** Per token at 256 requests in int8, loading alone takes 0.29 ms, calculating alone 0.32, both
  together 0.41. Even when no thread waits for any load, the two together take 0.385. So loading the next states early could gain at
  most 7% (4% in bf16); a model of the kernel says 2 to 3.5%, and nothing up to 32 requests. We did not build it.
- **The write-back of low-rank states is limited by its instructions**, about half of which are the cut. More states at a time, with
  fewer registers each, made rank 16 6 to 15% slower. A cut that costs nothing would save 8.5% of the time per token, one at half
  the cost about 4%, or 0.3% of a step in the server (all int8, 256 requests).

### Other engines, small batches and long prompts

Decode speed of Qwen3.5-4B on one H200, tokens per second (`scripts/experiments.sh speed`, then
`scripts/speed_table.py`). All servers get the same limits (512 requests, 8192 prompt tokens per step, 85% of the
memory); each number is the median of 2 to 4 runs. Runs in one server mostly differ by 0.1% (vLLM once by 2.7%), two
starts of the same server by up to 1.9%, so read differences below 2% as a tie.
SGLang as shipped, SGLang with FlashInfer's kernel, LeapQuant and ours in int8 (the rows without attention) were measured together
after the last change of our kernels (jobs 26328 to 26335), the others a day or two earlier.
The rows with `-r16` use our CUDA kernels, the row `-w8` still the Triton ones. "+ attention" is FlashInfer's attention kernel.

| prompt tokens | 128 | 128 | 128 | 128 | 128 | 128 | 4k | 4k | 4k | 4k | 4k | 4k | 16k | 16k | 16k | 16k | 64k | 64k | 64k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **requests at once** | **1** | **8** | **32** | **128** | **256** | **512** | **1** | **8** | **32** | **128** | **256** | **512** | **1** | **8** | **32** | **128** | **1** | **8** | **32** |
| SGLang as shipped | 320 | 2292 | 7205 | 16053 | 19550 | 21082 | 315 | 2132 | 5910 | 10512 | 11748 | 12250 | 304 | 1772 | 3734 | 4975 | 272 | 1055 | 1454 |
| SGLang, bf16 | 322 | 2389 | 7945 | 19805 | 25168 | 27710 | 316 | 2216 | 6398 | 11926 | 13428 | 14176 | 306 | 1834 | 3889 | 5245 | 273 | 1053 | 1459 |
| SGLang, bf16, FlashInfer kernel | **326** | 2391 | 8059 | 20174 | 25746 | 28459 | **321** | 2217 | 6468 | 12065 | 13557 | 14200 | **310** | 1835 | 3864 | 5163 | **276** | 1049 | 1427 |
| vLLM 0.35, bf16, buffered | 305 | 2325 | 8177 | 20143 | 24665 | 27548 | 301 | 2163 | 6504 | 12578 | 14161 | 14634 | 292 | 1800 | 3975 | 5435 | 261 | 1060 | 1505 |
| LeapQuant | 301 | 2284 | 8105 | 22256 | 29393 | 33221 | 291 | 2105 | 6461 | 12760 | 14598 | 15377 | 287 | 1768 | 3929 | 5399 | 258 | 1042 | 1472 |
| ours, average 16, bf16, `-w8` | 311 | 2358 | 8523 | 23702 | 31392 | 35203 | 307 | 2190 | 6770 | 13196 | 14924 | 15748 | 296 | 1818 | 4043 | 5413 | 265 | 1060 | 1464 |
| **ours, average 16, int8, `-w8-r16`** | 324 | **2469** | **9064** | 26222 | 36028 | 41204 | 320 | **2287** | 7103 | 13942 | 15872 | 16743 | 309 | 1884 | 4121 | 5492 | 275 | 1061 | 1463 |
| SGLang, bf16, FlashInfer kernel + attention | | | | | | | | | | | | | 307 | 1844 | 4125 | 5973 | 274 | 1108 | 1653 |
| LeapQuant + attention | 299 | 2271 | 8074 | 22762 | 30793 | 34324 | 295 | 2123 | 6489 | 13622 | 15979 | 17187 | 286 | 1773 | 4118 | 6049 | 256 | 1081 | 1631 |
| **ours, bf16, `-w8-r16` + attention** | 321 | 2450 | 8936 | 26368 | 36087 | 41388 | 317 | 2280 | 7083 | 14841 | 17554 | 18895 | 306 | **1888** | 4320 | 6287 | 273 | **1121** | 1656 |
| **ours, int8, `-w8-r16` + attention** | 320 | 2452 | 9002 | **26888** | **37073** | **42672** | 317 | 2280 | **7127** | **15008** | **17772** | **19128** | 306 | 1887 | **4349** | **6315** | 272 | 1118 | **1664** |

- **From 32 requests on ours is the fastest at every prompt length**, by 20% over LeapQuant at 256 x 128, 24% at 512 x 128, 11% at 256 x 4k
  and 4% at 128 x 16k, all with FlashInfer's attention kernel. At 32 x 64k the lead over dense bf16 is 1%, a tie.
- **The advantage shrinks with the prompt**, because the attention layers read 32 KiB per prompt token at every step and
  no state format changes that.
- **With 1 or 8 requests ours is level with or up to 3% ahead of** dense bf16 with SGLang's FlashInfer kernel. The Triton kernels were 2 to 6% behind.
- **int8 is at most 3% faster than bf16.** Its gain is the memory: 5 MiB per request instead of 9.
- **From 128 requests or 16k tokens on, change the attention kernel** (`--decode-attention-backend flashinfer`): up to 1.15x
  for dense and ours. With 1 to 32 requests and short prompts it is 1 to 3% slower.
- **Decode steps have to be recorded as CUDA graphs, for as many requests as you serve at once.** SGLang records up to 256 on
  its own; `lowrank_qwen.serve` asks for 512 (`--cuda-graph-max-bs-decode`), unless your options choose. That costs 1 to 3
  seconds at the start and 0.4% of the room for chats, and changes the speed at 32 and 256 requests by at most 1.2%, mostly
  upwards. Tokens per second through `lowrank_qwen.serve`, 128-token prompts, jobs 25808, 25809 and 25813 to 25816:

  | recorded up to | model | 32 requests | 256 | 512 | start of the server | room for tokens / states |
  |---|---|---:|---:|---:|---:|---:|
  | 256 | 4B | 9054, 9035 | 36046, 36151 | **10716, 10831** | 79.5 s, 78.1 s | 1,907,332 / 8785 |
  | 512 | 4B | 9046, 9038 | 36275, 36145 | **41257, 41040** | 80.2 s, 80.7 s | 1,900,584 / 8753 |
  | 256 | 9B | 6049 | 24517 | **10617** | 82.3 s | 1,697,409 / 7818 |
  | 512 | 9B | 6045 | 24807 | **28167** | 84.3 s | 1,690,811 / 7787 |
- **Reading prompts is as fast as in SGLang** since three changes in the plug-in. Seconds until all prompts are read, on the
  4B, median of 3 to 5 runs, ours in int8 with `-w8-r16`, jobs 25955, 25960, 25964 and 25971:

  | requests x prompt tokens | 1 x 128 | 32 x 128 | 256 x 128 | 512 x 128 | 32 x 4k | 32 x 16k |
  |---|---:|---:|---:|---:|---:|---:|
  | SGLang as shipped (float32) | 0.042 | 0.122 | 0.649 | | 1.80 | 7.83 |
  | SGLang, bf16, FlashInfer kernel | 0.040 | 0.115 | 0.645 | | 1.91 | 8.38 |
  | ours before | 0.062 | 0.176 | 0.926 | 1.79 | 2.19 | 9.33 |
  | + states of new prompts are not read | 0.049 | 0.147 | 0.817 | | 2.03 | 8.81 |
  | + compressing in one CUDA kernel | 0.044 | 0.123 | 0.668 | | 1.95 | 8.51 |
  | **+ FlashInfer's kernel for prompts: ours now** | **0.037** | **0.109** | **0.605** | **1.12** | **1.81** | **7.84** |

  - *Reading the stored states* before every step with prompts took 13 ms, nearly all on the CPU: a loop over the layers, and
    small tables copied to the GPU, which waits until everything before is done. New prompts start from zero and need none of
    it; for the others it takes 2 ms now.
  - *Compressing* after every step took 6 ms for one prompt and 27 ms for 64, see
    ["Compressing after a prompt"](#per-request-low-rank-state). These two were the whole distance to SGLang in bf16.
  - *FlashInfer's kernel for prompts* is 6 to 7% faster than the Triton one with long prompts. SGLang chooses it by itself only
    if the stored states are float32, so SGLang in bf16 does without it too. Ours are float32 while a prompt is read, so
    `lowrank_qwen.serve` asks for it (`--linear-attn-prefill-backend`).
  - SGLang's recorded graphs for prompts save about 30 ms with few short prompts. Ours always used them.
  - Where the time goes, from recordings of all GPU programs (`scripts/server_profile.py --prompts`, job 25979; milliseconds
    for all prompts together, 256 x 128 / 32 x 16k):

    | | in all | nothing runs | kernel for prompts | compressing |
    |---|---:|---:|---:|---:|
    | SGLang as shipped (float32) | 592 / 7833 | 131 / 93 | 23 / 425 | |
    | SGLang, bf16 | 583 / 8397 | 128 / 175 | 59 / 1017 | |
    | ours before | 982 / 9879 | 351 / 1969 | 59 / 955 | many small ones |
    | ours now | 548 / 7812 | 117 / 81 | 23 / 426 | 17 / 9 |

    So with long prompts most of the loss was a GPU that waited for the CPU.
  - *Split prompts* cost next to nothing now. SGLang reads at most 8,192 prompt tokens per step, so a prompt of 16k tokens is
    compressed after its first half and read back for the second. Without that step (a test that gives wrong answers), 32 of
    them take 7.89 instead of 7.90 s; in the old code 8.96 instead of 9.33 s (jobs 25971 and 25980). So we do not keep the
    full state of an unfinished prompt, which would take 48 MiB on the 4B. Of the 4k prompts none is split: two fill a step.
  - Decoding is as fast as before: within 1% at each of these six points (job 25971), and with MTP (`-w12`) 16,680 against
    16,724 tokens per second at 32 x 128 and 31,655 against 31,596 at 256 x 128 (job 26104).
  - The answers are as good as before: 921 of 1000 GSM8K problems against 928 and 922 in two runs of the old code, with MTP
    923 against 920. New and old answers are as far apart as two runs of the old code (mean gap of the log-probabilities
    0.0066 and 0.0062; after prompts of 16k tokens 0.0071 and 0.0083; job 25983).
    HMMT 2026 agrees: 82 and 81 of 132 solved with 24 and 29 unfinished, against 84 and 78 with 27 and 27 for the old code
    (jobs 26190 and 26191).
  - A chat's next turns also gain: 32 chats of 12 turns with the state carried take 27 to 29 s instead of 33 to 42 s, three runs
    each (job 26105).
  - Temporary memory on the 4B: 48 MiB per new prompt. Reading back the states of prompts that continue takes 112 MiB for
    one (105 before) and 1392 MiB for 16 (1536 before), jobs 25997 and 26103.
  - Without our CUDA kernels only the first change counts: `adaptive-u16-bf16` reads 256 x 128 in 0.78 s (job 26107).
- GSM8K, 200 problems: every row solves 182 to 190, which is within chance. LeapQuant's answers begin like the dense ones in
  88 to 100% of the cases from 32 requests on, ours in 77 to 87%.
- Slower at every batch size tried: TensorRT-LLM 1.3.0 (22329 at 256 requests), LMDeploy 0.18.0 (6376 at 32), and
  Modular MAX 26.8.0 from 32 requests on (4934 at 32, 17096 at 256; level with SGLang at one request).

**What to compare the speed with from now on:** `dense-flashinfer-bf16` everywhere (SGLang's and vLLM's other bf16 setups are at most 4%
faster anywhere), with the FlashInfer attention kernel on both sides from 16k prompt tokens on; and LeapQuant from 128 requests on.

**For equal accuracy, compare with float32 states**, since dense bf16 loses 15 points on [HMMT](#the-default-setup-on-hmmt): "SGLang as shipped"
up to 32 requests, and from 128 on SGLang with its buffer (`--enable-linear-replayssm`), which is 1.10x to 1.15x as fast as shipped there
([first table](#sglang-10), one run each; HMMT was not run with it).

```bash
scripts/setup_engines.sh                                             # once, for the vLLM rows
scripts/experiments.sh speed                                         # the table, about 10 minutes per row
LOWRANK_QWEN_CUDA=decode,fold scripts/experiments.sh speed adaptive-u16-int8-w8-r16    # one row
ATTENTION=flashinfer scripts/experiments.sh speed dense-flashinfer-bf16 adaptive-u16-bf16-w8
```

### The published kernels, one by one

The table above mixes a kernel with the server around it. Here every kernel runs alone: milliseconds per token for the
24 linear-attention layers of Qwen3.5-4B on one H200, same inputs, as a recorded CUDA graph, writing back included
(`scripts/kernel_race.py`). 45 variants of published kernels ran; these are the fastest of each kind. All numbers, links, licences, and what
could not run: [published_kernels.md](published_kernels.md).

| requests at once | MiB per request | 1 | 8 | 32 | 128 | 256 | 512 | error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *a full state, written every token* | | | | | | | | |
| SGLang as shipped, fp32 | 48.0 | 0.122 | 0.267 | 0.943 | 3.52 | 6.93 | 13.76 | 0.2% |
| SGLang, bf16 | 24.0 | 0.081 | 0.171 | 0.543 | 1.96 | 3.81 | 7.42 | 0.8% |
| best contest entry (kachua), fp32 | 48.0 | 0.069 | 0.244 | 0.817 | 3.12 | 6.30 | 12.63 | 0.5% |
| FlashInfer, bf16 | 24.0 | 0.056 | 0.163 | 0.501 | 1.82 | 3.54 | 6.97 | 0.7% |
| vLLM main branch, compiled, bf16 (also does the norm and gate) | 24.0 | 0.124 | 0.197 | 0.516 | 1.80 | 3.48 | 6.91 | 0.9% |
| SGLang int8, #54894 | 12.4 | 0.081 | 0.199 | 0.559 | 1.98 | 3.95 | 7.86 | 2.8% |
| *a full state, written every 16 tokens* | | | | | | | | |
| SGLang buffered, bf16 | 28.5 | 0.130 | 0.207 | 0.496 | 1.57 | 2.99 | 5.85 | 0.5% |
| vLLM ReplaySSM, bf16 | 28.5 | 0.157 | 0.230 | 0.518 | 1.60 | 3.03 | 5.90 | 0.5% |
| hybrid-llm-serving, bf16 | 28.5 | 0.170 | 0.303 | 0.641 | 1.61 | 2.85 | 5.62 | 0.5% |
| zz774ever, fp8 | 16.6 | 0.215 | 0.355 | 0.615 | 1.65 | 3.09 | 6.05 | 2.9% |
| LeapQuant, int8 | 20.3 | 0.183 | 0.246 | 0.455 | 1.17 | 2.09 | 3.99 | 0.5% |
| ReplaySSM authors, fp8, **reading only** | 44.0 | 0.113 | 0.142 | 0.251 | 0.732 | 1.34 | 2.71 | 2.0% |
| *low rank, written every 8 tokens* | | | | | | | | |
| **ours, average 16, bf16** | 9.0 | 0.064 | 0.088 | 0.158 | 0.427 | 0.760 | 1.42 | 0.5% |
| **ours, average 16, int8** | 5.0 | 0.068 | 0.078 | 0.124 | 0.305 | 0.526 | 0.959 | 1.8% |

(Ours without rank 16. With it, int8 takes 0.555 ms at 256 requests and bf16 0.787: [table](#kernels-in-cuda-int8-and-rank-16).)

- **Error**: distance of the output from the same recurrence in float64, after 64 to 96 tokens. The inputs have few
  directions, so that our cut loses nothing and only rounding is left. On fully random inputs a low rank cannot work: ours is
  then 60% off, while the others stay within 0.3 points of the column. Real text is in between: see the accuracy tests above.
- **From 8 requests on nothing is faster than ours.** The nearest complete kernel is LeapQuant, 2.7x slower at 256
  requests. Reading the authors' fp8 states takes 1.8x as long as our whole step, and their kernel that writes them
  needs a Blackwell GPU.
- **With one request FlashInfer is faster**, 0.056 against 0.064 ms. That is time to start a kernel, not to move states, and
  0.4% of a step of about 3 ms.
- **Every kernel that writes a full state each token is limited by main memory**: at 256 requests that takes at least
  6.0 ms in fp32 and 3.0 ms in bf16 at the 4.27 TB/s we measured. The best are at 6.30 and 3.48 ms. Reading
  alone takes half of that, still twice our time. So no better kernel can reach ours with a full bf16 state.
- **Smaller numbers alone do not help much**: SGLang's int8 kernel is no faster than bf16, 2.5 times above what memory
  allows. STEPQuant (6 bits) and int8 storage in vLLM are slower than fp32.

**Kernels explain the servers.** Milliseconds per step (server) or per token (kernel) relative to SGLang with bf16 states,
128 prompt tokens. The servers of the table above still ran our Triton kernels, so those are timed here too:

| requests at once | 1 | 8 | 32 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|
| SGLang fp32: server / kernel | +0.02 / +0.04 | +0.14 / +0.10 | +0.41 / +0.40 | +1.56 / +1.56 | +3.04 / +3.12 | +6.02 / +6.34 |
| FlashInfer bf16 | -0.06 / -0.03 | -0.05 / -0.01 | -0.08 / -0.04 | -0.14 / -0.14 | -0.25 / -0.27 | -0.63 / -0.45 |
| LeapQuant | +0.21 / +0.10 | +0.15 / +0.07 | -0.08 / -0.09 | -0.70 / -0.79 | -1.45 / -1.72 | -2.96 / -3.43 |
| ours, Triton kernels | +0.11 / +0.07 | +0.04 / +0.07 | -0.27 / -0.19 | -1.06 / -1.06 | -2.02 / -2.18 | -3.93 / -4.35 |
| **SGLang buffered** | **+0.64 / +0.05** | **+0.58 / +0.04** | **+0.38 / -0.05** | **+0.08 / -0.39** | **-0.29 / -0.82** | **-0.80 / -1.57** |

Only SGLang's buffered states lose time around the kernel, 0.4 to 0.8 ms per step: the GPU stands idle there (1.57 ms in
the table of "What limits the kernels"). So they fall behind FlashInfer at 128 requests although their kernel is faster.
From this table we expected 319, 2470, 8990, 25900, 35000 and 39700 tokens per second with our CUDA kernels in int8, without rank 16.
The server then gave 324, 2470, 9065, 26349, 36241 and 41230, so the kernel times carry over within 4%.

**Ideas in the other kernels**, none worth taking over now: moving the query back through the buffer, so that the
state is multiplied only once (zz774ever, MIT), saves arithmetic, which is not our limit; prefetching and writing past the
cache (vLLM's main branch, Apache-2.0) gains it 4%, and our reads already do the like. Writing past the cache in our
write-back is untested.

```bash
scripts/fetch_kernels.sh ../kernels; export KERNELS=$PWD/../kernels LOWRANK_QWEN_CUDA=decode,fold
sbatch --time=00:03:00 slurm/python.sbatch scripts/kernel_race.py --only "ours, average 16"  # our rows
sbatch --time=00:10:00 slurm/python.sbatch scripts/kernel_race.py                            # all
VENV=.venv-vllm sbatch --time=00:05:00 slurm/python.sbatch scripts/kernel_race.py --environment vllm
VENV=.venv-leapquant sbatch --time=00:03:00 slurm/python.sbatch scripts/kernel_race.py --environment leapquant
PYTHONPATH=src:scripts python scripts/kernel_race.py --table results/kernels/*.jsonl
```

## How to run

```bash
# 1. Record states of the dense model on calibration text (one GPU, about 4 minutes each).
sbatch --time=00:20:00 slurm/calibrate.sbatch --sources wiki+chat --out artifacts/stats/general.pt
sbatch --time=00:20:00 slurm/calibrate.sbatch --sources gsm8k --out artifacts/stats/gsm8k.pt
sbatch --time=00:20:00 slurm/calibrate.sbatch --sources wiki+chat+gsm8k --count 258 --out artifacts/stats/mixed.pt
sbatch --time=00:15:00 slurm/calibrate.sbatch --sources wiki+chat --split test --count 64 --seed 1 \
    --out artifacts/stats/general-heldout.pt

# 2. Build the bases and submit the benchmark jobs (each: SGLang server + client, a few minutes).
scripts/experiments.sh quick        # every configuration on GSM8K + MMLU
scripts/experiments.sh variants     # follow-ups
scripts/experiments.sh long         # reasoning-mode GSM8K, AIME
scripts/experiments.sh throughput
scripts/experiments.sh chat         # long multi-turn chats, all kinds of state

# 3. Tables.
python scripts/report.py
python scripts/state_report.py --calibration artifacts/stats/general.pt --heldout artifacts/stats/general-heldout.pt
```

One configuration by hand:

```bash
python scripts/make_basis.py --stats artifacts/stats/general.pt --method state_pca --rank 16 \
    --out artifacts/bases/state_pca-r16.safetensors
sbatch --time=00:10:00 slurm/bench.sbatch state_pca-r16 gsm8k:1000 mmlu:500
sbatch --time=00:15:00 slurm/check.sbatch state_pca-r16    # SGLang vs. PyTorch reference
```

Outside Slurm, the plug-in is switched on with two environment variables:

```bash
SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_ext LOWRANK_QWEN_BASIS=/path/to/basis.safetensors \
    python -m sglang.launch_server --model-path Qwen/Qwen3.5-4B --disable-radix-cache
```

The per-request state needs no statistics and no basis file; the configuration name carries
the rank and the rule (`greedy`, `rotate`, `weakest` or `svd`, see below). `weakest` is the default, and names leave it out:
`adaptive-r16-bf16`.

```bash
scripts/experiments.sh adaptive     # everything in the per-request section below
sbatch --time=00:10:00 slurm/bench.sbatch adaptive-r16-rotate gsm8k:1000
sbatch --time=00:10:00 slurm/check.sbatch adaptive-r16-rotate

python -m lowrank_qwen.serve --state adaptive-r16-rotate --model-path Qwen/Qwen3.5-4B   # without Slurm
```

SGLang only prints a warning if a plug-in fails to import and then serves the stock model. The batch scripts and
`lowrank_qwen.serve` guard against that; otherwise check its log for `Gated DeltaNet ... active`.

## Results with a fixed basis

Decoding is greedy unless noted. "±" below is one standard error; two dense runs differ on 5 of
1000 GSM8K problems (92.2% and 92.3%), so differences under about 2 points are noise.

### Rank sweep with the plain recipe

State PCA, the same rank for every head (the paper's SPARE-U), calibrated on 256 sequences of
2048 tokens of Wikipedia and chat text.

| rank | state per request | GSM8K | MMLU | GSM8K, reasoning mode | state energy kept (held-out) |
|---:|---:|---:|---:|---:|---:|
| dense | 48 MiB | 92.2% | 71.6% | 81.7% | 100% |
| 128 (rotation only) | 48 MiB | 92.6% | 71.0% | | 100% |
| 64 | 24 MiB | 91.4% | 69.8% | 72.6% | 96.5% |
| 32 | 12 MiB | 84.2% | 63.6% | 56.8% | 91.4% |
| 24 | 9 MiB | 78.2% | 60.0% | | 89.0% |
| 16 | 6 MiB | 73.6% | 54.8% | 23.4% | 85.5% |
| 12 | 4.5 MiB | 61.3% | 54.0% | | 82.9% |
| 8 | 3 MiB | 47.0% | 47.8% | | 79.2% |
| 4 | 1.5 MiB | 21.6% | 39.4% | | 72.7% |

Standard errors: about ±0.8 to ±1.6 points on GSM8K, ±2.2 on MMLU.

Reasoning mode uses the sampling settings of the Qwen3.5 model card and a 4096-token limit.
Greedy decoding is not usable there: even the dense model then loops on a fifth of the
problems. Compression mostly fails by not finishing: 174 of 1000 dense answers hit the token
limit, 269 at rank 64, 430 at rank 32, 760 at rank 16.

### What changes the outcome at 4x and 8x

| variant | GSM8K, rank 32 | MMLU, rank 32 | GSM8K, rank 16 | MMLU, rank 16 |
|---|---:|---:|---:|---:|
| state PCA, uniform rank (SPARE-U) | 84.2% | 63.6% | 73.6% | 54.8% |
| heterogeneous ranks, paper's rule (SPARE-H) | 82.3% | 61.6% | 69.7% | 56.4% |
| heterogeneous ranks, pooled-spectrum rule | **88.1%** | **69.0%** | 78.7% | **60.0%** |
| input PCA instead of state PCA | 83.0% | 64.6% | 64.1% | 51.6% |
| keep a subset of key coordinates (pivoted QR) | 33.9% | 40.0% | 1.5% | 20.4% |
| random subspace | 0.1% | 10.0% | 1.4% | 8.2% |
| rescale projected keys and queries to unit length | 1.4% | 1.4% | 0.0% | 2.0% |
| calibrate on GSM8K training problems | | | **82.2%** | 57.6% |
| calibrate on general text + GSM8K training problems | | | 77.2% | 56.2% |

- **Paper's rule** (Eq. 8): give more rank to heads whose *individual* states have flatter
  spectra. Here that starves the early layers (layer 0 gets rank 4 at a mean of 16), which
  are the ones a fixed basis serves worst.
- **Pooled-spectrum rule** (`--allocation pooled-greedy`): the same greedy procedure, but
  driven by how much of the *average* state each extra basis vector captures. It moves rank
  to the early layers. This is our addition, not part of the paper.
- **Unit-length keys** collapse the model in the PyTorch reference too (perplexity 5985
  instead of 7.6). A key that lies mostly outside the subspace has a short projection, which
  normally makes its write weak; rescaling turns it into a full-strength write of noise.
- In reasoning mode the in-domain calibration also helps but does not rescue rank 16:
  39.0% instead of 23.4% (dense 81.7%).

### Which layers are sensitive

Only one third of the 24 GDN layers is cut to rank 16; the rest keep full rank.

| compressed layers | GSM8K | MMLU |
|---|---:|---:|
| first third | 87.5% | 63.2% |
| middle third | 86.8% | 61.4% |
| last third | 92.5% | 71.4% |

### Decode throughput

Tokens per second on one H200, 128-token prompts (`scripts/throughput.py`). Other jobs were
running on the node, so treat these as rough. (Re-measured on 2026-12-22 together with the
per-request configurations below.)

| configuration | state per request | batch 32 | batch 128 | batch 256 |
|---|---:|---:|---:|---:|
| dense | 48 MiB | 6710 | 15810 | 19636 |
| rank 32 | 12 MiB | 5902 (0.88x) | 18136 (1.15x) | 25968 (1.32x) |
| rank 16 | 6 MiB | 6162 (0.92x) | 18746 (1.19x) | 28420 (1.45x) |

At small batches the projection costs more than the smaller state saves. The server's state
pool for 256 requests shrinks from 12 GB to 1.5 GB at rank 16.

### State statistics

`scripts/state_report.py`, held-out Wikipedia and chat text, 768 heads:

- Effective rank (dimensions needed for 95% of a state's energy): median 3, 90% of heads at
  most 9, maximum 40, out of 128.
- Share of state energy kept at rank 16: 99.3% if every state gets its own best basis, 85.5%
  with one fixed state-PCA basis, 79.3% with input PCA, 57.1% with coordinate pruning, 12.4%
  with a random subspace.

Perplexity hides the damage: on held-out text it moves from 7.55 (dense) to only 7.82 at
rank 16, while the next-token distribution is 0.32 nats (KL divergence) away from the dense
one and the benchmarks drop sharply (`scripts/fidelity.py`).

### AIME

73 problems (2022-2024), reasoning mode, 16384-token limit: dense solves 9, rank 16 solves 0.
The dense model itself hits the token limit on 64 of the 73, so this says little beyond
"rank 16 is not better".

## Per-request low-rank state

Each state is low-rank on its own, but its subspace moves with the text; that is what defeats
a fixed basis. So the basis is kept per request (`src/lowrank_qwen/adaptive.py`).

**How it works**

- A state `S` (128 x 128) is stored as two thin factors, `S = L R^T`, with `L` and `R` both
  128 x `r` and the columns of `R` orthonormal. Each pair of columns is one direction the
  state holds. One request carries 24 x 32 x 256 x `r` float32 values: 12 MiB at `r` = 16
  (4x smaller than dense), 6 MiB at `r` = 8 (8x).
- A token reads the state and adds one rank-one write. Both are exact on the factors. The
  write can add one new direction (the part of the key outside the basis), so afterwards the
  state is cut back to `r` directions by one of four rules:
  - `svd`: drop the weakest direction exactly. This is the best rank-`r` approximation and
    needs a small decomposition per head and token.
  - `greedy`: overwrite the weakest stored column if the new direction is stronger. No
    decomposition. Its weakness: the stored columns are old key directions, not the state's
    strongest directions, so "weakest column" overestimates what can be dropped for free.
  - `rotate`: `greedy`, after one round of rotations between 8 pairs of columns (the Jacobi
    SVD method, spread over tokens: after 15 tokens every column has met every other). The
    columns keep turning towards the state's strongest directions. Still no decomposition.
  - `weakest`: the rule of ReBasis (arXiv 2612.27979), rebuilt from the paper's text. Three inverse
    iterations find the weakest direction almost exactly, and a reflection moves it into a column
    of its own, which is dropped. Needs a small matrix inverse per head and token. The bfloat16
    version is ours: the paper keeps float32 factors ([details](#the-weakest-rule-in-bfloat16)). States that are cut back
    every few tokens (`-w8`) have to drop several directions at once. Our CUDA kernels, which the default setup uses, do
    not drop them one by one: they choose the strongest directions by elimination and subspace iteration
    (`src/lowrank_qwen/sglang_adaptive/cuda/cut.h`).
- A prompt is processed by SGLang's stock kernel on a dense state that exists only during
  that forward pass. The result is compressed by two rounds of subspace iteration with
  Gram-Schmidt, for all layers together. SGLang reads at most 8,192 prompt tokens per step, so longer
  prompts, and those at the border of two steps, are compressed after each of their pieces.
- In SGLang the token step (`greedy`, `rotate`, `weakest`) and the Gram-Schmidt pass are single fused
  Triton kernels (`src/lowrank_qwen/sglang_adaptive/kernels.py`). Nothing is calibrated.

**Accuracy**

| state | per request | GSM8K | GSM8K, reasoning mode (two runs) |
|---|---:|---:|---:|
| dense | 48 MiB | 92.2% | 81.7%, 80.2% |
| fixed basis, rank 32 | 12 MiB | 84.2% | 56.8% |
| per-request rank 16, `rotate` | 12 MiB | 92.9% | 85.7%, 85.6% |
| per-request rank 16, `greedy` | 12 MiB | 91.9% | 83.9%, 83.0% |
| per-request rank 16, `svd` | 12 MiB | 92.5% | |
| fixed basis, rank 16 | 6 MiB | 73.6% | 23.4% |
| per-request rank 8, `rotate` | 6 MiB | 91.6% | 84.8%, 84.2% |
| per-request rank 8, `greedy` | 6 MiB | 90.5% | 76.6%, 76.9% |
| per-request rank 4, `rotate` | 3 MiB | 90.5% | |
| per-request rank 4, `greedy` | 3 MiB | 87.6% | |

- Standard errors are about 0.9 points on GSM8K. Reasoning mode samples its tokens; two runs
  of the same configuration differ by up to 1.5 points.
- `rotate` matters at small ranks: at rank 8 it is worth 8 points in reasoning mode.
- In reasoning mode the rank-16 and rank-8 `rotate` runs score 3 to 5 points *above* dense,
  in both runs. They hit the 4096-token limit less often (129 to 151 of 1000 answers; dense
  174 and 189). We have not looked into why, and it is one benchmark.
- **MMLU says nothing about this scheme.** Its answer is a single token, and the first
  generated token still comes from the dense prompt pass, before the state is compressed.
  Every per-request configuration matches dense on all 500 questions.

**Token-level drift.** KL divergence of the next-token distribution from the dense model's,
on 32 held-out sequences of 1024 tokens (`scripts/fidelity.py`). Here the state is low-rank
from the first token on, which is harsher than serving. "Dense, truncated every n" is a
dense state replaced by its best rank-16 approximation every n tokens (a simulation; it
saves no memory).

| state | per request | KL from dense (nats) |
|---|---:|---:|
| fixed basis, rank 16 | 6 MiB | 0.324 |
| fixed basis, rank 32 | 12 MiB | 0.195 |
| per-request rank 16, `greedy` / `rotate` / `weakest` / `svd` | 12 MiB | 0.118 / 0.081 / 0.058 / 0.058 |
| per-request rank 8, `greedy` / `rotate` / `weakest` / `svd` | 6 MiB | 0.211 / 0.128 / 0.094 / 0.092 |
| per-request rank 4, `greedy` / `rotate` | 3 MiB | 0.338 / 0.215 |
| dense, truncated to rank 16 every 256 / 64 / 16 tokens | 48 MiB | 0.029 / 0.044 / 0.055 |

How often an exact truncation happens matters little (0.029 to 0.058). The cheap rules sit
between that and the fixed basis; `rotate` closes 60 to 70% of the gap between `greedy` and
`svd`. Perplexity is not a usable signal here: it is 7.55 for dense and between 7.1 and 7.6
for every per-request row.

**Speed.** One decode step of the state update, per layer, on random inputs
(`scripts/step_speed.py`):

| update | batch 32 | batch 256 |
|---|---:|---:|
| dense, SGLang's kernel | 0.07 ms | 0.32 ms |
| per-request rank 16, `greedy`, fused kernel | 0.03 ms | 0.08 ms |
| per-request rank 16, `rotate`, fused kernel | 0.03 ms | 0.10 ms |
| per-request rank 16, `svd` (PyTorch + GPU solver) | 1.39 ms | 5.94 ms |

The same rules written as separate PyTorch operations are roughly 10 to 20 times slower than
the fused kernels, and slower than the dense kernel.

**Compressing after a prompt.** The arithmetic for one prompt is small: about 3 GFLOP and a few
passes over 48 MiB, which is 0.1 to 0.2 ms at this GPU's measured limits (49 TFLOP/s, 4.3 TB/s).
Going layer by layer took 7 ms, nearly all of it spent on starting some 200 tiny GPU operations.
Ways to do it, on real states at rank 16 (one-off benchmark; "energy lost" is the share of the
state's energy the result misses, 0.30% at best on a quarter of these states):

| method | energy lost | 1 prompt | 64 prompts together |
|---|---:|---:|---:|
| layer by layer, 2 rounds (before) | 0.290% | 7.29 ms | 17.8 ms |
| **all layers in one call, 2 rounds (used)** | 0.290% | 0.32 ms | 15.1 ms |
| the same, 1 round | 0.325% | 0.21 ms | 10.1 ms |
| the same, 1 round, starting from the previous turn's basis | 0.375% | 0.15 ms | 6.7 ms |
| the same, 2 rounds, float64 Cholesky-QR instead of Gram-Schmidt | 0.290% | 2.81 ms | 40.8 ms |
| everything in a single Triton kernel, 2 rounds | 0.290% | 3.13 ms | 194 ms |

Waiting to compress several chats together gains little on top: 0.24 ms per prompt instead of
0.32 ms. In the server, the time to the first token of a short prompt went from 69 ms to 52 ms
(dense: 51 ms). `scripts/step_speed.py` reproduces the first two rows on random states.

These numbers are for one rank everywhere. Uneven ranks in int8 brought back many small operations: 6 ms for one prompt of
the 4B and 27 ms for 64. On an H100 or H200 one kernel in plain CUDA now does it (`sglang_adaptive/cuda/first_cut.cu`), in
0.3 and 3.4 ms. It takes the same steps as the PyTorch code, but keeps a state in the shared memory of one GPU core, so it
reads the state from the slow main memory only once. The results are the same within rounding: at rank 16, after 4000 tokens
of real text, both miss 9.24% of the state (the norm of the error over the norm of the state), and the two results are as far
from each other (1.14%) as two runs of the PyTorch code with other random numbers (1.13%). Jobs 25962, 25965 and 25968.

Decode throughput of the whole server (544 instead of 288 new tokens per request, which is less
noisy than the fixed-basis table above; dense moves by less than 3% between the two):

| configuration | state per request | batch 32 | batch 128 | batch 256 |
|---|---:|---:|---:|---:|
| dense | 48 MiB | 6650 | 15485 | 19654 |
| per-request rank 16, `rotate` | 12 MiB | 7689 (1.16x) | 20548 (1.33x) | 28140 (1.43x) |
| per-request rank 16, `greedy` | 12 MiB | 7740 (1.16x) | 21454 (1.39x) | 29606 (1.51x) |
| per-request rank 8, `rotate` | 6 MiB | 7917 (1.19x) | 23128 (1.49x) | 32919 (1.67x) |
| per-request rank 8, `greedy` | 6 MiB | 8126 (1.22x) | 23464 (1.52x) | 33579 (1.71x) |

Unlike the fixed basis, this is faster than dense at batch 32 too. With the `svd` rule the
GSM8K run generated 718 tokens per second, against about 6500 for dense and the cheap rules.

**Long chats.** 64 chats of 49 turns each (`scripts/chat.py`). The first message lists locker
codes of 32 or 256 people; then a GSM8K problem and a question about one person's code
alternate, 24 times. Chats end at 10,000 to 14,000 tokens on average. Two ways to serve it:

- *Resend*: every turn sends the whole chat and the server reads it again. The state is
  rebuilt from a dense one each time, so errors cannot add up across turns.
- *Carry*: the server keeps the state between turns (an SGLang streaming session) and reads
  only the new message. Only the compressed state carries the recurrent memory.

| state | per request | math, resend | math, carry | recall, resend | recall, carry |
|---|---:|---:|---:|---:|---:|
| **32 codes** | | | | | |
| dense | 48 MiB | 94.0% | 94.2% | 99.4% | 99.4% |
| per-request rank 16, `rotate` | 12 MiB | 93.8% | 92.6% | 99.5% | 98.6% |
| per-request rank 8, `rotate` | 6 MiB | 93.4% | 92.0% | 99.5% | 98.0% |
| per-request rank 8, `greedy` | 6 MiB | 91.1% | 90.5% | 99.4% | 98.2% |
| per-request rank 4, `rotate` | 3 MiB | 90.2% | 89.7% | 99.5% | 97.9% |
| fixed basis, rank 16 | 6 MiB | 64.6% | 64.5% | 89.5% | 89.6% |
| **256 codes** | | | | | |
| dense | 48 MiB | 93.4% | 93.4% | 98.8% | 98.8% |
| per-request rank 16, `rotate` | 12 MiB | 93.6% | 92.4% | 98.7% | 98.2% |
| per-request rank 8, `rotate` | 6 MiB | 91.9% | 91.3% | 98.8% | 96.6% |
| per-request rank 8, `greedy` | 6 MiB | 91.5% | 90.4% | 98.9% | 96.0% |
| per-request rank 4, `rotate` | 3 MiB | 90.7% | 87.4% | 99.0% | 93.7% |
| fixed basis, rank 16 | 6 MiB | 63.2% | 63.2% | 34.1% | 35.6% |

Each cell is 1536 answers. Difference from dense in points, both lists pooled, ± one standard
error over chats:

| state | math, resend | math, carry | recall, resend | recall, carry |
|---|---:|---:|---:|---:|
| per-request rank 16, `rotate` | 0.0 ± 0.4 | -1.3 ± 0.4 | 0.0 ± 0.1 | -0.7 ± 0.2 |
| per-request rank 8, `rotate` | -1.0 ± 0.4 | -2.2 ± 0.4 | +0.1 ± 0.1 | -1.8 ± 0.3 |
| per-request rank 4, `rotate` | -3.3 ± 0.5 | -5.2 ± 0.6 | +0.1 ± 0.1 | -3.3 ± 0.4 |

- Dense scores the same both ways, so the losses in *carry* come from the compression.
- **The loss is there from the start and does not grow at rank 16 and 8.** The gap to dense in
  the last third of a chat is no larger than in the first third, within noise. Rank 4 is
  different: with 256 codes its recall gap grows from 3 to 7 points.
- A wrong code is almost never garbled: every wrong answer of the per-request states is the
  code of another person on the list. The model picks the wrong entry.
- The attention layers keep their full key-value cache in all of these runs and probably help
  with recall. The test does not separate the two kinds of memory.

Drift along a text shows the same: KL divergence from dense on 16 sequences of 8192 tokens,
each made of twelve unrelated chats, low-rank from the first token on, by eighth of the text
(`scripts/fidelity.py --sources longchat --parts 8`):

| state | mean | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed basis, rank 16 | 0.352 | 0.349 | 0.314 | 0.319 | 0.358 | 0.435 | 0.414 | 0.304 | 0.319 |
| per-request rank 16, `rotate` | 0.108 | 0.058 | 0.091 | 0.087 | 0.115 | 0.191 | 0.189 | 0.061 | 0.067 |
| per-request rank 8, `rotate` | 0.166 | 0.116 | 0.154 | 0.145 | 0.173 | 0.256 | 0.257 | 0.111 | 0.114 |
| per-request rank 4, `rotate` | 0.272 | 0.211 | 0.271 | 0.241 | 0.286 | 0.402 | 0.373 | 0.204 | 0.189 |

The drift goes up and down with the text (every state has its peak in the same place) and ends
about where it began.

### Storing the factors in bfloat16

`adaptive-r16-rotate-bf16` stores both factors in bfloat16 (8 bits of precision instead of 24) and
still computes in float32. That halves the state and the memory traffic. Two things are needed.

**Random rounding.** 21 to 25% of the heads forget less than 0.2% per token, which is less than half a
bfloat16 step, so rounding to the nearest number can cancel it. The factors are rounded up or down
at random instead, so that they are right on average. On our texts nearest rounding did as well.

**A basis that stays orthonormal.** The rules assume that the columns of `R` have length 1 and are at
right angles. Before 2026-12-23 nothing enforced that, and errors piled up: after 1,024 tokens some
squared column lengths were off by 40 in float32 and by 500 in bfloat16. In float32 this did not
change the results; in bfloat16 it ended in NaN on long texts. The step now does three things:

- It removes the part of the key that lies inside the basis *twice*, since the first pass leaves
  rounding errors that are large next to a small remainder.
- It repairs each pair of columns just before rotating it (one Newton step towards orthonormal
  columns, with the opposite change to `L`, so that the state stays the same).
- It accepts a new direction only if the remainder is at least twice as long as what the second pass
  removed. A new column inherits the basis error times (second correction / remainder). When that
  factor stays above 1, the error feeds itself: in one recorded case it went from 0.03 to a complete
  breakdown in 12 tokens.

The last rule is the one that matters most. The recorded case, continued with 256 different random
roundings, and the drift test of 16 texts x 8192 tokens:

| when a new direction is accepted | recorded case: broken | drift test, rank 16 bf16 |
|---|---:|---:|
| remainder longer than 0.016 (a fixed limit for bfloat16) | 112 of 256 | NaN |
| **remainder at least 2x the second correction (used)** | 0 of 256 | 0.105 (float32: 0.105) |

With the final rule none of the 12,288 rank-16 states of that test broke, in two runs with different
rounding; their largest basis error (an entry of `R^T R` against the identity) was 0.029.

| Qwen3.5-4B | per request | GSM8K | reasoning mode | drift | math, resend / carry | recall, resend / carry |
|---|---:|---:|---:|---:|---:|---:|
| dense, bf16 | 24 MiB | 92.0% | 77.9% | | 93.1% / 93.4% | 98.8% / 98.8% |
| rank 16, float32 | 12 MiB | 92.9% | 85.0% | 0.105 | 93.0% / 92.8% | 98.6% / 98.2% |
| rank 16, bf16 | 6 MiB | 92.5% | 84.7% | 0.105 | 93.3% / 92.8% | 98.8% / 98.0% |
| rank 8, float32 | 6 MiB | 91.7% | 85.1% | 0.169 | 92.1% / 91.5% | 98.7% / 96.0% |
| rank 8, bf16 | 3 MiB | 91.5% | 85.3% | 0.169 | 92.1% / 91.5% | 98.9% / 96.4% |

(One run each; chats with 256 codes; all rows include the repair. The tables above this section
were measured before it and agree within noise.)

- **bfloat16 costs no measurable accuracy** next to float32 at the same rank.
- **It is mostly a memory gain.** The server is 3 to 6% faster at rank 16 and under 1% faster at rank
  8 (three models, batch 256). Halving the traffic does not halve the time, because arithmetic and
  exchanges between GPU threads now take longer than memory: rank 16 needs 1.9 ms per step on the
  4B where the traffic alone needs 0.8 ms.
- The acceptance rule costs the rank-8 bf16 kernel 11% (2.69 to 2.99 ms on the 27B, about 1% of a
  whole step) and the other kernels nothing measurable. We did not find out why.

### The `weakest` rule in bfloat16

`weakest` has no repair step of its own. In float32 it does not need one: over 8,192 tokens of 16 real
chats the largest basis error is 1e-5. In bfloat16 it does. We compared four repairs on those chats
(rank 16, 12,288 states, a PyTorch prototype; time of the state work on the 4B at batch 256):

| repair at every token | drift | largest basis error | states that broke | kernel time |
|---|---:|---:|---:|---:|
| float32, no repair | 0.067 | 9e-6 | 0 | 4.2 ms |
| none | NaN | NaN | 248 | 2.7 ms |
| **one column against all others, in turn (used)** | 0.067 | 0.04 | 0 | 2.9 ms |
| one column, picked at random | 0.068 | 0.09 | 0 | 2.9 ms |
| each pair of columns, as in `rotate` | 0.067 | 0.02 | 0 | not built |
| all columns against each other | 0.067 | 0.01 | 0 | 15.4 ms |

- All repairs that work drift as little as float32, so the simplest fast one is used
  (`adaptive._repair_column`). At rank 8 the drift is 0.120, also as in float32.
- "In turn" uses one counter for the whole server, raised once per decode step. The other way, moving all
  columns along by one place, takes 14 ms with 32 GPU threads per head at rank 16 and 4.5 ms with 64.
  Probably the 32 threads run out of registers; we did not check.
- At rank 8 the repair costs more time than the smaller state saves: 1.6 ms against 1.4 ms in float32.
- Float32 `weakest` at rank 16 is also faster with 64 threads (4.2 ms instead of 6.0 ms), so it uses them.
- In the whole server on the 4B (one run each, `slurm/compare.sbatch`; dense: 19,372 tokens per second at
  batch 256, 92.3% on GSM8K; LeapQuant: 1.42x, 92.3%):

  | `weakest` | per request | batch 32 | batch 128 | batch 256 | GSM8K |
  |---|---:|---:|---:|---:|---:|
  | rank 16 | 12 MiB | 1.08x | 1.14x | 1.24x | 92.1% |
  | rank 16, bf16 | 6 MiB | 1.08x | 1.23x | 1.37x | 92.4% |
  | rank 8 | 6 MiB | 1.18x | 1.44x | 1.60x | 92.2% |
  | rank 8, bf16 | 3 MiB | 1.19x | 1.43x | 1.63x | 91.9% |

- In a stress test on made-up states chosen to be difficult, no state broke in 5.8 billion bfloat16
  updates, but the basis error reached 0.25 (float32 on the same inputs: 0.18). The real chats stay
  far below that.

### Very long answers: HMMT

The test of the ReBasis paper: the 33 problems of HMMT February 2026, 4 answers each, reasoning mode, up to
81,920 tokens per answer, same sampling settings. We added the 30 problems of 2025. Scores of 2026 are the mean
of two runs with different random seeds, those marked ¹ and all of 2025 are one run. The difference from dense is
paired by problem over both years, with a 95% interval. `weakest` is our rebuild of ReBasis's rule.

| state | per request | 4B, 2026 | 4B, 2025 | against dense | 9B, 2026 | 9B, 2025 | against dense | both models |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 48 MiB | 61.4% | 69.2% | | 72.7% | 80.0% | | |
| **uneven, average 16, `weakest`, bf16** | 6 MiB | 66.7% | 70.8% | +3.6 ± 5.3 | 69.7% | 82.5% | -0.4 ± 2.9 | **+1.6 ± 3.1** |
| uneven, average 12, `weakest`, bf16 | 4.5 MiB | 64.0% | 72.5% | +3.0 ± 6.4 | 67.4% | 80.0% | -2.8 ± 4.5 | +0.1 ± 4.3 |
| rank 16, `weakest`, bf16 | 6 MiB | 61.0% | 65.8% | -1.8 ± 5.6 | 66.3% | 80.8% | -3.0 ± 4.8 | -2.4 ± 3.5 |
| rank 16, `weakest` | 12 MiB | 62.1%¹ | | +0.8 ± 4.9 | 65.2%¹ | | -7.6 ± 6.5 | -3.4 ± 3.0 |
| rank 15, `weakest` (the paper's) | 12 MiB | 61.4% | 62.5% | -3.2 ± 5.0 | 64.4% | 75.8% | -6.3 ± 3.3 | -4.8 ± 3.2 |
| uneven, average 8, `weakest`, bf16 | 3 MiB | 54.5% | | -6.8 ± 5.2 | 59.5% | | -13.3 ± 7.1 | -10.0 ± 4.6 |
| rank 8, `weakest`, bf16 | 3 MiB | 55.7% | | -5.7 ± 4.6 | 60.6% | | -12.1 ± 6.8 | -8.9 ± 4.9 |
| rank 8, `weakest` | 6 MiB | 58.7% | | -2.7 ± 5.4 | 61.7% | | -11.0 ± 6.7 | -6.8 ± 5.3 |
| rank 7, `weakest` (the paper's) | 6 MiB | | | | 57.6%¹ | 58.3% | -18.3 ± 6.6 | |
| rank 16, `rotate` | 12 MiB | | | | 59.8%¹ | | -12.9 ± 7.1 | |
| rank 16, `rotate`, bf16 | 6 MiB | 50.0%¹ | | -11.4 ± 7.9 | 61.4%¹ | | -11.4 ± 6.6 | -11.4 ± 6.2 |
| rank 8, `rotate` | 6 MiB | | | | 37.1%¹* | | -35.6 ± 12.8 | |
| rank 8, `rotate`, bf16 | 3 MiB | 28.0%¹* | | -33.3 ± 12.7 | 25.0%¹* | | -47.7 ± 14.3 | -40.5 ± 12.7 |

\* Lower bounds: these runs were stopped early, with 34, 40 and 99 answers still going (in the order
of the table: 9B float32, 4B bf16, 9B bf16). They count as wrong.

- **Uneven ranks at average 16 and 12 are the only formats as good as dense over both models.** Average 16 is
  4.0 ± 3.1 points better than rank 16 everywhere in the same memory. Average 12 is 2.5 ± 3.7 points better than
  that with a quarter less memory, and 1.5 ± 2.9 below average 16: neither difference is certain. That the 4B scores *above* dense must be partly luck: a compressed state holds
  nothing that the dense one does not.
- **What fails with `rotate` is stopping, not arithmetic.** The text stays coherent, but it keeps checking
  itself and never ends: at rank 16, 38 to 57 of 132 answers reach the token limit (dense: 12 to 22).
- **The drop rule is the cause, not bfloat16.** On the 9B at rank 8 `weakest` scores 24.6 ± 11.1 points more than
  `rotate`. And `weakest` in bf16 is level with float32 at rank 16 (0.0 ± 3.2) and near it at rank 8 (-2.1 ± 3.3).
- **Against the paper's own numbers.** At rank 7 its 9B falls from 71.2% to 53.8%, ours by 18.3 ± 6.6 points: the
  same. At rank 15 it reports -0.8 (-6.4 to +4.9) on the 4B and 0.0 (-7.0 to +7.0) on the 9B, where we lose 6.3 ±
  3.3. With its 33 problems such a loss is easy to miss. On LiveCodeBench, with 131 problems, its
  9B at rank 15 does lose: 4.4 points (1.1 to 7.7).
- **One run says little.** Repeating a run with other random seeds moved its score by up to 4 points.
- The rows with `weakest` are a rebuild of the paper's method. The paper counts its workspace column in the memory but not in the rank,
  so its r15 has the size of our rank 16 and one direction less. It does not say where its inverse
  iteration starts or how it accepts a new direction; we start from the column that is weakest given
  the others, and accept as in the section above.
- The 4B run at rank 16 used an earlier version of the kernel, with larger rounding errors. On the 9B
  the earlier version scored 66.7% and the final one 65.2%.

**Three traps in the `weakest` kernel**, all found by tests or by reading the answers:

- `tl.dot` multiplies float32 matrices in TF32 by default, with about three digits. The rule needs
  `input_precision="ieee"`.
- Eliminating the new column after the others, from their finished inverse, has rounding errors of many
  times the ridge that keeps the inverse finite. On real states this gave NaN within three tokens at
  rank 8, while random test data passed. All columns now take part in one elimination.
- The inverse of a very small state overflows. The Gram matrix is scaled by the state's energy first.

The final kernel had no broken state in 4.4 billion updates of made-up states chosen to be difficult.

### Do errors build up? The strongest directions over 100,000 tokens

`scripts/direction_drift.py` runs the dense model over one text of 100,000 tokens (two HMMT answers) and follows
the exact state, its strongest directions, and the low-rank states next to it. `direction_drift_heads.py` splits
the errors by head. One text per model.

| error of the state, whole text | 4B | 9B |
|---|---:|---:|
| best possible at rank 16 | 7.1% | 8.0% |
| `weakest`, rank 16 | 8.0% | 9.1% |
| `weakest`, rank 16, bf16 | 9.2% | 10.3% |
| best possible at rank 8 | 12.8% | 14.3% |
| `weakest`, rank 8 | 14.1% | 15.8% |

- **The directions change a lot**: in the median head, half of the strongest 16 are others after 512 tokens.
- **Errors build up only at first.** One token after an exact reset the error is that of the best rank-16
  state. It grows for some thousand tokens (4B: 7.1%, 7.6% after 256 tokens, 7.9% after 4,096) and then stays
  (8.0% without any reset).
- **The important directions are not missed**: at rank 16 one of the true top 4 in at most 0.1% of the cases, of
  numbers 5 to 8 in 0.8%, of numbers 9 to 16 in 15%. Only at rank 8 are the missed ones mostly built by many small
  writes (260 to 390 tokens, against 18 for those it holds).
- **What is left is the rank itself, and it is very uneven**: a quarter of the states makes 86% of the squared
  error, mostly those that remember for thousands of tokens.

### Uneven ranks

`adaptive-u16[-bf16]` takes the memory of rank 16, but gives every state rank 4, 8 or 16, or keeps it
dense (`src/lowrank_qwen/uneven.py`). A dense 128 x 128 matrix is as large as the factors of rank 64, so there is no point
in ranks above that, and the fused kernel is slow above 16.

**How the ranks are chosen.** `python -m lowrank_qwen.calibrate` runs the dense model over 24 texts of 4,096 tokens (long
chats and worked GSM8K answers, no HMMT) and measures for every state what each rank would cost. The cost is
the change of the model's next-token distribution (KL divergence, to second order), from one backward pass per
text. `uneven.allocate` then finds the ranks with the smallest total cost in the given memory. It is done
once per model. (The math answers are the dense 4B's own, to problems of the GSM8K *test* set, so for uneven ranks our
GSM8K scores are not fully independent of the calibration. HMMT and LiveCodeBench are.)

The texts matter. Estimated error on one kind of text, relative to rank 16 everywhere, at average 16:

| | chosen on both | on chats | on math |
|---|---:|---:|---:|
| 4B, error on chats | 0.06 | 0.05 | 0.19 |
| 4B, error on math | 0.34 | 0.40 | 0.22 |
| 9B, error on chats | 0.07 | 0.06 | 0.12 |
| 9B, error on math | 0.09 | 0.14 | 0.07 |

**Repeating a calibration.** The cost of an error is a second-order estimate from random next tokens, and at single
positions it can be absurd. In a second calibration of the 4B one position of one text made 99% of the total, and the ranks
chosen by the mean over the texts were *worse* than rank 16 everywhere on math. More draws per position did not repair this.
Since then `lowrank_qwen.calibrate` takes the geometric mean over the texts. KL divergence from dense at average 16, float32,
8 texts of 2,048 tokens per cell, none of them used for calibration ("math" is GSM8K, then HMMT answers):

| ranks | 4B, chats | 4B, math | 9B, chats | 9B, math |
|---|---:|---:|---:|---:|
| rank 16 everywhere | 0.034, 0.049 | 0.0068, 0.0089 | 0.024, 0.050 | 0.0053, 0.0085 |
| shipped (mean, first calibration) | 0.011, 0.020 | 0.0042, 0.0048 | 0.012, 0.020 | 0.0032, 0.0044 |
| second calibration, mean | 0.026, 0.039 | 0.0114, 0.0124 | 0.014, 0.019 | 0.0040, 0.0052 |
| **second calibration, geometric mean** | 0.012, 0.021 | **0.0032, 0.0036** | 0.013, 0.018 | **0.0027, 0.0034** |

- The geometric mean is level with the shipped ranks on chats and 16 to 25% closer to dense on math. Two halves of the draws
  give the same rank to 94% (4B) and 96% (9B) of the states, against 56% and 87% with the mean.
- **On HMMT the new ranks are at least as good as the shipped ones.** Average 16, bf16, written back at every token, both on
  SGLang 1.0.1, problems and settings of [the section above](#very-long-answers-hmmt), two runs for 2026 and one for 2025;
  dense is from SGLang 0.5.10:

  | | 4B, 2026 | 4B, 2025 | 9B, 2026 | 9B, 2025 | against dense, both |
  |---|---:|---:|---:|---:|---:|
  | dense | 61.4% | 69.2% | 72.7% | 80.0% | |
  | shipped ranks | 65.5% | 66.7% | 67.8% | 81.7% | -0.4 ± 3.5 |
  | geometric mean | 65.5% | 75.0% | 70.8% | 83.3% | +2.8 ± 3.0 |

  The new ranks are 3.2 ± 3.2 points above the shipped ones in these runs, and 2.2 ± 2.7 when the earlier runs of the
  shipped ranks are counted too. So a gain is possible but not certain. In
  int8 with states written back every 8 tokens and rank 16 allowed (the release's default), it was
  +0.9 ± 4.1 on the problems of 2026. They were not tested on LiveCodeBench.
- **The shipped ranks are still the first ones**: the other scores in this file were measured with them.

**Ranks for another model.** `python -m lowrank_qwen.calibrate --model-path X --out ranks.pt`, then `lowrank_qwen.serve --ranks ranks.pt`.

- It takes 6 minutes on the 4B and 12 on the 27B, and brings its own texts. `scripts/calibrate_ranks.py` does the same in parts
  (`--part K/N`), for several GPUs, and is the one to use for Qwen4-35B-A3B.
- Without `--out` the result is `artifacts/ranks/<model>.pt`, below the folder you are in. `lowrank_qwen.serve` takes that file first when it
  is started there, **also for the 4B and 9B**, whose tested ranks come with the package and are never overwritten. Delete the file to go back.
- New ranks are untested ranks: run a benchmark with long answers before you rely on them. The 27B and Qwen4 scores in this
  file belong to ranks from the ordinary mean.
- Keep all 24 texts. A single one says little: with six random seeds, the cost that one chat predicts for rank 16 ran from 0.009 to
  0.068 (4B, job 25822).

| drift from dense (KL), float32 | 4B, chats | 4B, HMMT answers | 9B, chats | 9B, HMMT answers |
|---|---:|---:|---:|---:|
| rank 16 everywhere | 0.056 | 0.0101 | 0.062 | 0.0093 |
| **uneven, average 16** | 0.020 | 0.0060 | 0.024 | 0.0051 |
| uneven, average 12 | 0.031 | 0.0100 | 0.035 | 0.0095 |
| rank 8 everywhere | 0.108 | 0.0307 | 0.105 | 0.0286 |
| uneven, average 8 | 0.062 | 0.0245 | 0.071 | 0.0185 |

(8 texts of 8,192 tokens each, with the fused kernels; the script was not kept. `scripts/fidelity.py` measures
the same on chats with the slower reference.)

- **What is measured matters.** Ranks chosen by the lost share of the state's energy do not help (4B, average 16:
  0.067 on chats, 0.0104 on HMMT answers). Ten of the 768 states, all in the first six linear-attention layers, make 75% of the
  predicted cost, and two of them lose almost no energy.
- The prediction is too optimistic: it promised a drift more than 10 times smaller, and it became 2 to 3 times
  smaller. It leaves out how errors feed into each other from token to token and layer to layer.
- **At average 8 it does not help on HMMT**, although the drift is smaller too: -1.1 ± 3.4 points against rank 8
  everywhere. Its drift is still twice that of rank 16.
- **Between 12 and 8 the score breaks down**: average 12 is 8.7 ± 5.6 points above average 8 on the problems of 2026.
  We did not test anything in between.
- Speed on the 4B, tokens per second against dense, one run each:

  | | per request | batch 32 | batch 128 | batch 256 | GSM8K |
  |---|---:|---:|---:|---:|---:|
  | uneven, average 16 | 12 MiB | 1.00x | 1.19x | 1.35x | 92.8% |
  | uneven, average 16, bf16 | 6 MiB | 0.98x | 1.23x | 1.42x | 92.1% |
  | uneven, average 12, bf16 | 4.5 MiB | 1.00x | 1.27x | 1.47x | 92.6% |
  | uneven, average 8, bf16 | 3 MiB | 1.04x | 1.34x | 1.53x | 91.3% |

  At batch 32 it is slower than equal ranks: up to four kernel calls per layer instead of one, and their time
  hardly depends on the batch size below 256.
- Two traps in the kernels, both found by timing the server's own code: a program that holds a whole dense state
  in 32 threads, and addresses that come from a table, which hide from the compiler that they are aligned
  (rank 16 took 3.9 ms instead of 1.7 ms).
- **The parts are not new.** FastRebase and SinkState also give states different ranks and keep some dense, by the
  size of the state's singular values. Lee and Lee ([arXiv 2612.12939](https://arxiv.org/abs/2612.12939)) share a memory
  budget between heads by the effect on the model's loss (Fisher information), but remove channels for good. We found
  nobody who chooses the ranks of states that are updated at every token this way.

### Code: LiveCodeBench

HMMT is math, and so is half of the text the ranks were chosen on. So we also ran the 131 LiveCodeBench problems of
the ReBasis paper (contests of February to April 2025) on Qwen3.5-9B, with answers of up to 81,920 tokens. Dense and
uneven ranks answered each problem twice, the others once; "/" separates the two runs:

| | per request | solved | against dense | easy (31) | medium (39) | hard (61) | cut off |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 48 MiB | 64.9% | | 31 / 31 | 29 / 30 | 24 / 25 | 19 / 17 |
| rank 15 everywhere, `weakest`, float32 | 12 MiB | 61.8% | -3.1 ± 5.2 | 31 | 25 | 25 | 22 |
| rank 16 everywhere, `weakest`, bf16 | 6 MiB | 65.6% | +0.8 ± 5.7 | 31 | 31 | 24 | 13 |
| uneven, average 16, `weakest`, bf16 | 6 MiB | 64.9% | +0.0 ± 4.8 | 31 / 31 | 31 / 30 | 24 / 23 | 14 / 17 |
| uneven, average 12, `weakest`, bf16 | 4.5 MiB | 64.9% | +0.0 ± 5.1 | 31 / 30 | 31 / 26 | 24 / 28 | 14 / 20 |

Later, on SGLang 1.0 with the CUDA kernels, cutting back every 8 tokens. Dense got two more runs (four in all: 84, 86, 82, 90 of 131):

| | per request | solved of 131 | against dense | cut off |
|---|---:|---:|---:|---:|
| **average 16, int8, with rank 16** | 5.0 MiB | 88, 83 | 0.0 ± 3.7 | 19, 18 |
| average 16, int8, without | 5.0 MiB | 86, 88 | +1.1 ± 3.8 | 21, 18 |
| average 12, int8, with rank 16 | 4.2 MiB | 83, 79 | -3.4 ± 4.2 | 18, 19 |

- **No sign of a loss on code**, although no code was put into the calibration text on purpose. Dense and both
  uneven formats each solved 170 of 262. This can only rule out a loss of more than about 5 points.
- Our dense score agrees with the 65.1% of the paper. Its own format, rank 15 in float32, loses 4.4 points there
  with four answers per problem. Our one run points the same way (-3.1) but cannot confirm it.
- **This test does not separate the formats from each other.** Unlike on HMMT, rank 16 everywhere does as well as uneven ranks
  here. Two dense runs already disagree on 12 of the 131 problems.
- The answers are graded by the official runner inside a sandbox (`src/lowrank_qwen/livecodebench.py`, which also says how
  to fetch the files). Grading all 346 programs a second time gave the same verdicts.

### Long texts: RULER

Four tasks of [RULER](https://arxiv.org/abs/2404.06654) on the 4B, with its own generators and its score, the share of the right
answers that the reply contains. Two sets of 100 questions per task and length ("/" separates them), greedy decoding, no reasoning
mode, the default setup against dense float32 (jobs 26449 to 26452):

| | dense, 32k tokens | ours, 32k | dense, 64k | ours, 64k |
|---|---:|---:|---:|---:|
| find one of several hundred random keys (`niah_multikey_3`) | 99.0 / 100.0 | 99.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| follow a chain of variables (`vt`) | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| the 10 most common words (`cwe`) | 100.0 / 99.9 | 99.6 / 100.0 | 99.7 / 99.9 | 99.6 / 99.9 |
| the 3 most frequent codes (`fwe`) | 100.0 / 100.0 | 100.0 / 99.7 | 100.0 / 99.3 | 99.7 / 99.0 |

- **Compressed states lose next to nothing here**: 0.09 ± 0.08 points over all 1,600 questions. Ours does worse on 9 and better on 2.
- **These tasks are too easy to tell more.** The dense model is right on 99.5% of the questions, and the 8 attention layers, which we do
  not touch, can look facts up. They say little about understanding long documents.
- Most of the 9 are not wrong finds but bad copies: "obedience" for "obedient", "sustainance" for "sustenance", "udome" for "ugodme". That
  is the known weak spot of copying word for word. The dense model does it too, less often.

`scripts/fetch_ruler.sh` makes the questions. Then, for example:

```bash
LOWRANK_QWEN_CUDA=decode,fold sbatch --time=00:25:00 slurm/bench.sbatch adaptive-u16-int8-w8-r16 ruler-cwe-32k:100 ruler-cwe-32k-seed43:100
```

### The CUDA kernels on Qwen3.5-27B

The 27B has 48 linear-attention layers with 48 heads, three times as many states as the 4B and 9B (24 x 32).
`adaptive-u16-int8-w8` (uneven ranks 4, 8 or dense, average 16, written back every 8 tokens) with the kernels
in CUDA runs there without a change to the kernels. **Its successor is `adaptive-u16-int8-w8-r16`,** which may
also give a state rank 16: without that it loses points on HMMT on the 4B and 9B, which GSM8K is too easy to show. The
successor is as fast (second table). On HMMT 2026 it solves 109 of 132 problems, dense 112, with 11 against 7 unfinished answers: one run
each, so -2.3 ± 7.1 points ([table](#the-default-setup-on-hmmt)).

Tokens per second on one H200, median of 2 runs, `src/` as of commit `ea33eda`. The last three rows use
`--decode-attention-backend flashinfer`:

| prompt tokens | 128 | 128 | 128 | 128 | 128 | 4k | 4k | 4k | 4k | 16k | 16k | 16k | state per request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **requests at once** | **1** | **8** | **32** | **128** | **256** | **1** | **8** | **32** | **128** | **1** | **8** | **32** | |
| SGLang as shipped | 69.4 | 511 | 1770 | 4400 | 5466 | 68.9 | 494 | 1594 | 3408 | 67.8 | 452 | 1202 | 144 MiB |
| SGLang, bf16 | 69.7 | 530 | 1905 | 5206 | 6741 | 69.2 | 512 | 1703 | 3844 | 68.2 | 467 | 1267 | 72 MiB |
| SGLang, bf16, FlashInfer kernel | **70.4** | 529 | 1920 | 5351 | 6938 | **69.9** | 512 | 1714 | 3885 | **68.8** | 467 | 1272 | 72 MiB |
| LeapQuant | 68.0 | 520 | 1947 | 5736 | 7593 | 67.6 | 506 | 1740 | 4124 | 66.6 | 461 | 1296 | 144 MiB reserved |
| ours, bf16 | 70.1 | 540 | 2062 | 6299 | 8515 | 69.6 | 522 | 1821 | 4373 | 68.6 | 475 | 1330 | 27 MiB |
| ours, int8 | 70.2 | **543** | **2074** | **6471** | **8818** | 69.8 | **525** | **1836** | **4459** | 68.7 | **477** | **1341** | 15 MiB |
| *ours, int8, against the best baseline* | 1.00x | 1.03x | 1.07x | 1.13x | 1.16x | 1.00x | 1.03x | 1.06x | 1.08x | 1.00x | 1.02x | 1.03x | |
| SGLang, bf16, FlashInfer kernel | **70.0** | 528 | 1916 | 5380 | 6839 | **69.7** | 511 | 1722 | 4094 | **68.7** | 468 | 1302 | |
| LeapQuant | 67.3 | 518 | 1942 | 5796 | 7723 | 67.0 | 502 | 1747 | 4363 | 66.0 | 460 | 1332 | |
| ours, int8 | 69.8 | **541** | **2067** | **6491** | **8781** | 69.5 | **524** | **1844** | **4748** | 68.5 | **478** | **1374** | |

Runs in one server differ by at most 2.4%, except ours with FlashInfer attention at 256 requests (8607 and 8955).
Each server was started once. Larger batches with long prompts, and 64k prompts, were left out.

With rank 16 (`-r16`), tokens per second with 128-token prompts, median of 3 runs, commit `c7edac1`:

| requests at once | 32 | 128 | 256 | state per request |
|---|---:|---:|---:|---:|
| average 16, without rank 16 | 2074 | 6471 | 8843 | 15 MiB |
| average 16, with rank 16 | 2072 | 6460 | 8803 | 15 MiB |
| average 20, with rank 16 | 2068 | 6409 | 8757 | 17 MiB |

Another server with the second setup gave 2072, 6316 and 8783. It solves 195 of 200 GSM8K problems, dense 194.

Milliseconds per decode step at 256 chats, without rank 16:

| | state, every token | state, writing back | attention | rest | GPU idle | step |
|---|---:|---:|---:|---:|---:|---:|
| dense, bf16 | 12.50 | | 2.47 | 23.27 | 0.29 | 38.53 |
| ours, int8 | 1.46 | 0.38 | 2.59 | 24.07 | 0.31 | 28.82 |

States that cost nothing would make our step only 7% faster: the rest of the model takes 84% of it.

GSM8K, 1000 problems, paired by problem: dense 96.6%, ours int8 97.0% (+0.4 ± 0.6), LeapQuant 96.5% (-0.1 ± 0.2).

Estimated change of the output (KL divergence per token, `scripts/calibrate_ranks.py`) and the ranks chosen for it:

| | average | 4B | 9B | 27B | 27B: states at rank 4 / 8 / 16 / dense |
|---|---:|---:|---:|---:|---:|
| ranks 4, 8, dense (used above) | 16 | 0.0074 | 0.0055 | 0.0146 | 1216 / 672 / - / 416 |
| ranks 4, 8, 16, dense | 16 | 0.0037 | 0.0029 | 0.0080 | 1054 / 489 / 416 / 345 |
| ranks 4, 8, dense | 12 | 0.0124 | 0.0090 | 0.0356 | 1532 / 498 / - / 274 |
| ranks 4, 8, 16, dense | 12 | 0.0070 | 0.0054 | 0.0203 | 1374 / 417 / 292 / 221 |

- **Rank 16 nearly halves the estimated error**, on the 27B as on the smaller models.
- The 27B's mean is about twice the 4B's because of one of the 24 texts (0.17 at average 16 without rank 16). Its median
  text is better: 0.0032 against 0.0058.

To repeat it: `scripts/experiments.sh 27b ranks`, `speed`, `profile` and `code CONFIG...` (LiveCodeBench, with answers cut
at 49,152 tokens to fit into jobs of 30 minutes; dense solves 96 of 131, with 21 answers cut off) and `hmmt CONFIG...`.

### Qwen4-35B-A3B

Qwen4 keeps the Gated DeltaNet layers of Qwen3.5: 30 of its 40 layers, with 32 states of 128 x 128 each, so 960 states per
request. New are sparse attention in the other 10 layers (an indexer picks at most 2048 earlier tokens), four residual streams
and a table of n-grams (41 of the 114 GB of weights), which SGLang keeps in the host's memory; reading it takes 0.1 ms per
step. The plug-in needed one change: it sets the state layout on the class that both models inherit from.

**The gain hardly shrinks with long prompts,** unlike on Qwen3.5, because attention hardly grows: with 64k tokens per prompt
instead of 128, 16 requests decode only 2% slower (1757 and 1786 tokens per second). But the states are a smaller part of a
step: the experts take half of it.

Tokens per second on one H200, median of 3 runs (2 for 4k prompts and longer), dense in bf16 with the FlashInfer kernel, all
with `--qsa-indexer-dtype fp8_e4m3`:

| requests x prompt tokens | 1 x 128 | 32 x 128 | 128 x 128 | 256 x 128 | 512 x 128 | 128 x 4k | 32 x 16k | 16 x 64k | state per request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense, bf16 | 185 | 2755 | 7099 | 10296 | 14823 | 6936 | 2779 | 1708 | 30 MiB |
| ours, bf16 |  | 2877 | 7825 | 11933 |  | 7678 | 2907 |  | 11.3 MiB |
| ours, int8 | 196 | 2864 | 7874 | 12025 | 18619 | 7715 | 2915 | 1757 | 6.2 MiB |
| *ours, int8, against dense* | 1.06x | 1.04x | 1.11x | 1.17x | 1.26x | 1.11x | 1.05x | 1.03x | |

Each server was started once, dense at 32 to 256 requests twice (within 1%).

Against SGLang as shipped, with float32 states, in one job (27277, prompts of 128 tokens, median of 3 runs, `--qsa-indexer-dtype fp8_e4m3` for all):

| requests | 32 | 256 | 512 |
|---|---:|---:|---:|
| SGLang as shipped | 2602 | 8826 | 11984 |
| dense, bf16, FlashInfer kernel | 2767 | 10365 | 14866 |
| **ours, int8** | 2881 | 12097 | **18686** |
| *ours against as shipped* | 1.11x | 1.37x | **1.56x** |
| *ours against bf16* | 1.04x | 1.17x | 1.26x |

**Reading the prompts is as fast as in SGLang** since the changes [described for the 4B](#other-engines-small-batches-and-long-prompts).
Seconds until all are read, median of 5 runs (3 to 7 for long ones and the old code):

| requests x prompt tokens | 1 x 128 | 32 x 128 | 256 x 128 | 32 x 4k | 32 x 16k | jobs |
|---|---:|---:|---:|---:|---:|---|
| SGLang as shipped (float32) | 0.068 | 0.181 | 0.844 | 3.10 | 12.9 | 26053, long prompts 25956 |
| SGLang, bf16 | 0.068 | 0.180 | 0.850 | 3.23 | 13.6 | 25956 |
| ours before | 0.08 | 0.22 | 1.11 | 3.33 | 13.9 | 25956 |
| **ours, int8** | **0.062** | **0.170** | **0.820** | **3.07** | **12.9** | 26053, long prompts 25978 |

Compare short prompts only within a job: they depend on how busy the CPU is. In job 25978 our new code took 0.090, 0.201 and
0.872 s for them and the old one 0.134, 0.326 and 1.39 s, and 15.8 s for 32 prompts of 16k tokens.

Milliseconds per decode step (kernels on two GPU streams overlap, so the parts add up to more than the step):

| | states | experts | attention, with choosing tokens | step |
|---|---:|---:|---:|---:|
| 32 requests, prompts of 128 tokens: dense | 0.54 | 8.0 | 0.38 | 12.1 |
| 32 requests, prompts of 16k tokens: dense | 0.54 | 7.6 | 0.76 | 12.0 |
| 32 requests, prompts of 16k tokens: ours, int8 | 0.17 | 7.5 | 0.75 | 11.5 |
| 256 requests, prompts of 128 tokens: dense | 4.38 | 14.0 | 0.96 | 24.7 |
| 256 requests, prompts of 128 tokens: ours, bf16 | 0.95 | 13.9 | 0.96 | 21.3 |
| 256 requests, prompts of 128 tokens: ours, int8 | 0.69 | 13.9 | 0.97 | 21.0 |
| 512 requests, prompts of 128 tokens: dense | 8.56 | 15.7 | 1.66 | 34.7 |
| 512 requests, prompts of 128 tokens: ours, int8 | 1.27 | 15.6 | 1.66 | 27.5 |

Dense runs of Qwen4 here have bf16 states, except for two float32 runs of HMMT. GSM8K, 1000 problems, paired by problem: dense 96.8%, int8 96.6% (-0.2 ± 0.8), bf16 96.7% (-0.1 ± 0.9). GSM8K is too
easy to show the losses we found with long answers on Qwen3.5. **On HMMT 2026**, two runs each, int8 solves 109 and 110 of 132, dense float32 118 and 109
(ours -3.0 ± 4.4 points) and dense bf16 111 and 105 ([table](#the-default-setup-on-hmmt)). LiveCodeBench was not run.

Against the PyTorch reference (12 prompts, 96 tokens each): share of the server's tokens that it would also pick, and mean
difference of their log-probabilities:

| server | reference in the same format | dense reference |
|---|---:|---:|
| dense | | 97.9%, 0.031 |
| every state stored dense (`adaptive-u64-bf16-w8`) | 97.9%, 0.033 | 97.8%, 0.031 |
| bf16, average 16 | 97.6%, 0.040 | 98.0%, 0.039 |
| int8, average 16 (reference in bf16) | 97.7%, 0.038 | 97.7%, 0.038 |
| bf16, every state at rank 4 | **97.4%, 0.041** | 96.0%, 0.072 |

At average 16 the compression changes less than the noise between server and reference, so only the last row shows that the
plug-in computes what it should. On Qwen3.5-4B the noise is at most 0.008; why it is larger here we do not know. (SGLang keeps
Qwen4's keys and values in bf16 on the H200, not in 4 bits, as an earlier version of this text said.)

The ranks come from `scripts/calibrate_ranks.py` as on the other models (10 seconds per text). Qwen4's states are a little harder to
compress: 2.2% of their energy lies outside 16 directions, 0.9 to 1.3% on Qwen3.5. Two of the 24 texts cause most of the estimated
error, so more texts could give better ranks.

    export MODEL=/path/to/Qwen4-35B-A3B MEM_FRACTION=0.85 LOWRANK_QWEN_CUDA=decode,fold SGLANG_ARGS="--qsa-indexer-dtype fp8_e4m3"
    sbatch --time=00:10:00 slurm/python.sbatch scripts/calibrate_ranks.py --model $MODEL --part 0/1  # then --merge
    GSM8K=1000 sbatch --time=00:15:00 slurm/throughput.sbatch adaptive-u16-int8-w8-r16

`$MODEL` is a folder with the weights and `tokenizer-compat/`; nothing in it is run as code. Images are switched off, and guessing
ahead (MTP) is not supported.

### Limits

- `rotate` and `greedy` are not safe for very long answers (section above). `weakest` is much better. That uneven
  ranks lose nothing on HMMT holds to about 2 points at average 16 and 4 points at average 12 when states are cut
  at every token: 63 problems and 3 runs per model cannot show less. For the default, cut every 8 tokens, it holds to about 3
  points on the 9B and 4 on the 4B, where about 4 points more answers also stay unfinished.
- Kimi Linear had two runs of HMMT, GLM-5.3-Flash two per format and one with dense states ([numbers](kimi-linear.md)). Kimi K3 ran only cut to its first layers.
- Uneven ranks are calibrated per model, on the 4B, 9B, 27B and Qwen4-35B-A3B so far, and only built for `weakest`.
- Carrying the compressed state across turns costs a little accuracy (table above). Reading
  the chat again avoids the recall loss and part of the math loss (all of it at rank 16), at
  the price of the extra prompt work.
- Chats with many short turns are as fast as dense, not faster: with the state carried, the
  32-code chats took 199 s at rank 16 and 208 s at rank 8, and 209 s with dense states (one run
  each, side by side). Before the layers were compressed together it was 239 s.
- During prefill a request still has a dense 48 MiB state, for the length of that call. When
  many prompts run together, fewer layers are held at once, to keep this under 768 MiB for up
  to 384 prompts (`PromptStates`).
- Not supported: SGLang's prefix cache for recurrent states (the server runs with
  `--disable-radix-cache`). The fused kernels need a power-of-two
  rank. The `svd` rule cannot be recorded into a CUDA graph.
- Guessing ahead (speculative decoding, several tokens per step) works with the model's extra head (MTP). With int8
  states, a buffer of 8 rows and short prompts it is 1.1x (32 requests) to 1.2x (128 and more) as fast as dense with MTP. **It is off by
  default and experimental.** It does not cost accuracy by itself, but ours needs a buffer of 12 rows with it, which is slower and was
  run on HMMT with the 4B only. See its own page: [spec-dec.md](spec-dec.md).
- **Copying text word for word is a weak spot in chats.** Where a chat repeats earlier text (a chorus, for instance) and dense is over 90%
  sure of the next token, average 16 with rank 16 prefers another one 11 (4B) to 18 (9B) times in 1,000. This rests on 16 chats, and two or
  three of them hold most of the cases. HMMT and LiveCodeBench do not show it, and there is no benchmark for it yet.
- Tested on math problems and code lookups: up to 14,000 tokens of context, and up to 81,920 on HMMT.
  Programming was tested on the 9B only. Long documents and other languages are untested.
- The compressed model is close to dense but not the same: see the KL divergence above, and
  the unexplained gain in reasoning mode.
- Keeping the state between turns needs care in SGLang 0.5.10: by our reading of its
  code, a streaming session of a hybrid model can end up with a wrong state under default
  settings. `slurm/chat.sbatch` names the two causes and the flags that avoid them.
- PyTorch's batched GPU eigensolver (`torch.linalg.eigh`) fails to converge on some real
  states. That is why the prompt-end compression uses Gram-Schmidt and the `svd` rule uses
  `torch.linalg.svd`, which falls back to a slower solver by itself.

## Compared with SinkState, FastRebase and LeapQuant

The closest work is **ReBasis** ([arXiv 2612.27979](https://arxiv.org/abs/2612.27979)), which we found
after building ours: it also tracks a fixed-rank basis per request on every token, in one fused
kernel. It drops the weakest direction almost exactly (three inverse iterations and a reflection),
where `rotate` does one cheap round of rotations. It keeps float32 factors, does not discuss errors of
the basis, and names low rank plus quantisation as future work. It released no code that we know
of. Our rebuild of its drop rule is tested in
[Very long answers](#very-long-answers-hmmt), where it beats `rotate`; it is **not part of the
comparison below**, which used `rotate` and answers of up to 4,096 tokens. The paper reports up to 1.61x on Qwen3.5-4B at batch 256 (rank 15,
in vLLM on an RTX PRO 6000).

Three other recent papers shrink the same states. All run here in the same SGLang server through the
same wiring (`src/lowrank_qwen/sglang_states.py`), so only the state format differs:

- **SinkState** ([arXiv 2611.14246](https://arxiv.org/abs/2611.14246)): low rank per request, with
  a rank that moves on its own. New tokens wait in a buffer; every 8 tokens an SVD folds them in.
- **FastRebase** ([arXiv 2612.28739](https://arxiv.org/abs/2612.28739)): low rank per request, with
  one rank per head set beforehand. Every 16 tokens a cheaper update folds the buffer in.
- **LeapQuant** ([arXiv 2609.38166](https://arxiv.org/abs/2609.38166)): not low rank but 8-bit
  numbers, requantised every 16 tokens.

**LeapQuant runs its authors' kernels. SinkState and FastRebase released no code: those two are
our rebuilds from the papers**, checked against the papers' equations but not tuned by their
authors. Read their speed as a lower bound (see below).

Decode tokens per second at batch 256 on one H200, and GSM8K (1,000 problems, about ±0.7 points):

| | Qwen3.5-4B | | | Qwen3.5-27B | | | Qwen3.5-35B-A3B | | |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **state** | **MiB** | **tokens/s** | **GSM8K** | **MiB** | **tokens/s** | **GSM8K** | **MiB** | **tokens/s** | **GSM8K** |
| dense | 48 | 19654 | 92.3% | 144 | 5530 | 95.4% | 60 | 9032 | 96.0% |
| dense, bf16 | 24 | 24072 (1.22x) | 92.0% | 72 | 6448 (1.17x) | 95.4% | 30 | 10197 (1.13x) | 95.5% |
| SinkState (rebuilt) | 25 | 22514 (1.15x) | 92.5% | 93 | 6016 (1.09x) | 95.7% | 22 | 10182 (1.13x) | 95.5% |
| FastRebase (rebuilt) | 29 | 22507 (1.15x) | 92.5% | 100 | 6110 (1.10x) | 95.6% | 29 | 9985 (1.11x) | 95.6% |
| LeapQuant | 20 | 27519 (1.40x) | 92.3% | 61 | 7243 (1.31x) | 96.1% | 25 | 10988 (1.22x) | 96.6% |
| ours, rank 16 `rotate` | 12 | 28510 (1.45x) | 92.9% | 36 | 7241 (1.31x) | 96.0% | 15 | 10950 (1.21x) | 96.2% |
| ours, rank 8 `rotate` | 6 | 32763 (1.67x) | 91.7% | 18 | 8155 (1.47x) | 95.5% | 7.5 | 11795 (1.31x) | 95.3% |
| ours, rank 16 `rotate`, bf16 | 6 | 30212 (1.54x) | 92.5% | 18 | 7577 (1.37x) | 95.7% | 7.5 | 11323 (1.25x) | 95.6% |
| ours, rank 8 `rotate`, bf16 | 3 | 33053 (1.68x) | 91.5% | 9 | 8179 (1.48x) | 95.1% | 3.8 | 11849 (1.31x) | 95.3% |

(MiB per request counts buffers and assumes storage without gaps, at the ranks states have at the
end of a prompt.) With reasoning mode on, about 2,100 tokens per answer, Qwen3.5-4B scores 80.8%
dense, 77.9% dense bf16, 83.3% SinkState, 83.1% FastRebase, 80.9% LeapQuant, 85.0% rank 16, 85.1%
rank 8, 84.7% rank 16 bf16 and 85.3% rank 8 bf16 (one run each, about ±1.2 points, 13 to 21% of the
answers cut off by the token limit).

- **Accuracy does not separate the methods** on these tests; none is measurably worse than dense.
- **In bf16, rank 16 is 3 to 10% faster than LeapQuant and rank 8 is 8 to 20% faster**, with 3 to 7
  times less state. In float32 rank 16 ties with it. LeapQuant has the more cautious format: it
  keeps every direction.
- **Dense bf16 is the baseline to beat in speed.** It is one server flag and already gives 1.13x to 1.22x. But it loses 15 points on
  [HMMT](#the-default-setup-on-hmmt), which the tests here are too short to show.
  Next to it, rank 16 bf16 gives 1.26x / 1.18x / 1.11x on 4B / 27B / 35B-A3B and rank 8 bf16 1.37x /
  1.27x / 1.16x.
- **Larger models gain less**, although their states are larger: the rest of the model grows
  even more. State work is about half of a 4B step, 40% on the 27B and 30% on the 35B-A3B, so even
  states that cost nothing would give only about 2.0x / 1.7x / 1.4x.

The state work alone, per decode step at batch 256 (`scripts/format_speed.py`), next to the
memory traffic it cannot go below (`scripts/roofline.py`):

| | 4B | bound | 27B | bound | 35B-A3B | bound |
|---|---:|---:|---:|---:|---:|---:|
| dense | 6.5 ms | 6.0 | 19.2 ms | 18.1 | 8.1 ms | 7.5 |
| dense, bf16 | 4.0 ms | 3.0 | 11.9 ms | 9.1 | 5.1 ms | 3.8 |
| SinkState (rebuilt) | 4.1 ms | 1.8 | 12.2 ms | 6.6 | 4.6 ms | 1.5 |
| - of which clean-up | 2.2 ms | 0.4 | 5.9 ms | 1.3 | 2.8 ms | 0.3 |
| FastRebase (rebuilt) | 4.9 ms | 1.6 | 13.3 ms | 5.9 | 5.1 ms | 1.5 |
| - of which clean-up | 2.9 ms | 0.2 | 7.1 ms | 0.6 | 3.3 ms | 0.2 |
| LeapQuant | 2.2 ms | 1.2 | 6.2 ms | 3.7 | 2.7 ms | 1.5 |
| ours, rank 16 | 2.3 ms | 1.5 | 6.6 ms | 4.5 | 2.9 ms | 1.9 |
| ours, rank 8 | 1.1 ms | 0.8 | 3.0 ms | 2.3 | 1.4 ms | 0.9 |
| ours, rank 16, bf16 | 1.9 ms | 0.8 | 5.3 ms | 2.3 | 2.3 ms | 0.9 |
| ours, rank 8, bf16 | 1.0 ms | 0.4 | 3.0 ms | 1.1 | 1.3 ms | 0.5 |
| ReBasis's rule (rebuilt), rank 16 | 4.2 ms | 1.5 | | | | |
| ReBasis's rule (rebuilt), rank 8 | 1.4 ms | 0.8 | | | | |
| ReBasis's rule, rank 16, bf16 | 2.9 ms | 0.8 | | | | |
| ReBasis's rule, rank 8, bf16 | 1.6 ms | 0.4 | | | | |

**How fair is this to the two rebuilds?**

- Their clean-up (folding in the buffer) is half or more of their time and is where better kernels
  would help. If it cost *nothing*, the server would reach about 1.43x / 1.26x / 1.27x (SinkState, on
  4B / 27B / 35B-A3B) and 1.54x / 1.33x / 1.27x (FastRebase): about level with our rank 16 in bf16,
  and behind our rank 8 on every model.
- Both rebuilds store float32, like their papers. We have not tried them in bf16, which would shrink
  them too, so compare them with our float32 rows.
- SinkState's state work is 1.6x to 1.8x faster than dense here; its paper reports 1.03x to 1.95x
  on Qwen3.5-9B. FastRebase is 1.3x to 1.6x faster here, while its paper reports at least 2.4x
  (other models, on an H100): our rebuild is clearly slower than the original.
- SinkState's helper that removes redundant directions on the CPU is missing. In the 4B server the
  mean rank was 33, with a quarter of the states at the cap of 64; the states at the end of our
  calibration texts need 26. So its real state is larger than the table says.
- FastRebase's ranks were calibrated on 128 texts of our own (Wikipedia and chats), not WikiText-2.
- Compressing a prompt takes our code about 12 ms for these two (64 directions, computed more
  carefully), against 0.3 ms for rank 16. It is not part of the decode numbers.

To repeat it: `scripts/setup_leapquant.sh`, then `scripts/experiments.sh spectra` (records the ranks
that states need) and, when those jobs are done, `scripts/experiments.sh compare`.

## How this compares with the paper

Reproduced on Qwen3.5-4B:

- States are strongly low-rank (their Fig. 1a), and a fixed PCA basis keeps a similar share of
  state energy as they report (85.5% at rank 16 and 96.5% at rank 64 here; 81-87% and 97-98%
  for their two settings).
- A PCA basis is far better than pruning key coordinates, and state PCA is at least as good as
  input PCA (their Tables 1 and 3).
- The memory saving and a decode speed-up of the reported size (1.3x to 1.5x).

Not reproduced:

- No loss at 4x compression. Here 4x costs about 8 points on both benchmarks.
- Heterogeneous ranks beating uniform ranks.

Things that differ from the paper and may explain part of the gap:

- The model and the tasks. The paper uses OLMo Hybrid 7B and Granite 4.0 H-Small on six
  short-answer tasks (at most 48 generated tokens). Qwen3.5-4B is smaller, three quarters of
  its layers are GDN layers, and GSM8K needs a few hundred generated tokens.
- Calibration data. The paper does not say what it calibrated on; the choice matters a lot
  here.
- The rank bounds of SPARE-H are not given in the paper; we use a quarter and four times the
  mean rank.
- Our pruning baseline is a stand-in for the paper's DRRQR baseline, not its implementation.
- Heterogeneous ranks are stored zero-padded to the widest head, so they give the quality but
  not the memory saving of a packed layout. The "state per request" column counts the packed
  size.
- No custom kernels: SGLang's stock Triton kernels run on the smaller state.

## How it is checked

- `tests/` (some need a GPU, LiveCodeBench or, for LeapQuant, `.venv-leapquant`, and are skipped without).
  - Fixed basis: the compact recurrence equals the dense recurrence fed with projected keys;
    chunked and token-by-token kernels agree; a full-rank basis reproduces the dense model;
    SGLang's kernels on compact states match the PyTorch reference for batched prefill and
    decode.
  - Per-request state: with enough rank every rule reproduces the dense rule; the `svd` rule
    equals a dense state cut by an exact SVD after every token; rotations leave the state
    unchanged and converge to its SVD; the compression converges to the exact truncated SVD;
    the fused kernels match the PyTorch rules column for column at every step, and the
    plug-in matches the reference for batched prefill and decode.
  - bfloat16: random rounding is right on average and slow forgetting survives it; the basis stays
    orthonormal when keys hardly leave it; a step does not amplify errors of the basis (this one
    fails with either fixed limit we used before).
  - `weakest`: loses at most 5% more than exact truncation; extremely small and large states stay finite;
    its fused kernel matches the PyTorch rule on random tokens and on repeating tokens (the second
    one fails with the kernel that broke on real states). In bfloat16, repairing the columns in turn
    restores the basis and keeps the state.
  - Uneven ranks: the memory adds up and nothing overlaps; the allocation beats equal ranks; on states scattered
    over the pool, prompts and decode steps match the reference and touch nothing else.
  - Published methods: every format follows a dense state through 66 decode steps, including a
    request that joins halfway; buffered tokens are exact until the first clean-up; FastRebase's
    clean-up equals its Algorithm 1 and SinkState's equals an exact SVD, in float64.
- `slurm/check.sbatch`, server against PyTorch reference on the tokens the server generated:

  | server | reference in the same configuration | dense reference |
  |---|---:|---:|
  | fixed basis, rank 16 | same token 99.5%, log-prob gap 0.006 | 88.1%, 0.35 |
  | per-request rank 16, `rotate` | 99.4%, 0.014 | 98.2%, 0.025 |
  | per-request rank 16, `greedy` | 98.8%, 0.013 | 97.5%, 0.035 |
  | per-request rank 16, `rotate`, with the basis repair | 98.7%, 0.014 | 98.2%, 0.024 |
  | per-request rank 16, `rotate`, bf16 | 98.8%, 0.015 | 98.2%, 0.025 |
  | per-request rank 8, `rotate`, bf16 | 98.8%, 0.016 | 97.1%, 0.043 |
  | Qwen3.5-9B, per-request rank 16, `weakest` (earlier kernel) | 99.9%, 0.005 | 99.3%, 0.016 |
  | Qwen3.5-9B, per-request rank 8, `weakest` | 99.7%, 0.006 | 97.7%, 0.033 |
  | Qwen3.5-9B, per-request rank 16, `weakest`, bf16 | 100.0%, 0.005 | 99.4%, 0.016 |
  | Qwen3.5-9B, per-request rank 8, `weakest`, bf16 | 99.5%, 0.006 | 97.6%, 0.034 |
  | uneven, average 16, `weakest` (4B) | 99.2%, 0.006 | 98.6%, 0.016 |
  | uneven, average 16, `weakest`, bf16 (4B) | 99.5%, 0.006 | 98.2%, 0.018 |
  | uneven, average 12, `weakest`, bf16 (4B) | 99.5%, 0.007 | 97.9%, 0.022 |
  | uneven, average 8, `weakest`, bf16 (4B) | 99.5%, 0.006 | 96.8%, 0.039 |
  | Qwen3.5-9B, uneven, average 16, `weakest`, bf16 | 99.8%, 0.006 | 98.8%, 0.015 |
  | Qwen3.5-9B, uneven, average 12, `weakest`, bf16 | 99.6%, 0.005 | 98.4%, 0.019 |
  | Qwen3.5-9B, uneven, average 8, `weakest`, bf16 | 99.6%, 0.006 | 97.1%, 0.034 |

  The last column also shows how close each server stays to the dense model.
- Long chats: the client checks on every turn that the server saw exactly the expected tokens
  and re-read only what the mode says, and dense scores the same in both modes.
- Serving a rank-128 fixed basis (a pure rotation) through the plug-in gives dense accuracy.

## Code map

| path | what it is |
|---|---|
| `src/lowrank_qwen/subspace.py` | calibration statistics, rank allocation, basis construction |
| `src/lowrank_qwen/hf_reference.py` | PyTorch reference of both kinds of low-rank state; state recorder for calibration |
| `src/lowrank_qwen/sglang_ext/gdn_subspace.py` | SGLang plug-in, fixed basis: compact state pool and projecting GDN kernels |
| `src/lowrank_qwen/adaptive.py` | per-request factors in plain PyTorch: the token step, the four rules, prompt-end compression |
| `src/lowrank_qwen/serve.py` | starts SGLang with per-request states |
| `src/lowrank_qwen/calibrate.py`, `calibration/` | measures the costs that uneven ranks are chosen by, for any dense Qwen3.5-type model; its math texts |
| `src/lowrank_qwen/uneven.py`, `ranks/` | uneven ranks: choosing them from the calibrated costs, and where each state goes in the pool; the costs of the 4B and the 9B |
| `src/lowrank_qwen/sglang_adaptive/` | SGLang plug-in, per-request factors: `gdn_adaptive.py` (state pool, prefill, decode), `kernels.py` (fused Triton kernels), `delayed.py` (the same with a buffer), `guessing.py` (several tokens per step) and `cuda/` (the kernels of both, and the one that compresses after a prompt, in plain CUDA) |
| `src/lowrank_qwen/sglang_states.py` | what all per-request plug-ins share: the hooks into SGLang and the `StateStore` interface of a state format |
| `src/lowrank_qwen/kda.py`, `sglang_kda/` | per-request factors for KDA states (Kimi Linear, K3, GLM-5.3-Flash): reference in PyTorch, store, SGLang plug-in |
| `src/lowrank_qwen/layerwise.py` | Kimi and GLM read from disk one layer at a time, to measure ranks on one GPU |
| `src/lowrank_qwen/sglang_baselines/` | SGLang plug-in, published methods: `buffered.py` and `kernels.py` (SinkState, FastRebase), `leapquant_store.py`, `spectra_recorder.py` |
| `src/lowrank_qwen/spectra.py`, `formats.py` | recorded singular values, the ranks that follow; size and memory traffic of every format |
| `src/lowrank_qwen/data.py` | calibration text, benchmarks, the long-chat scenario, answer grading |
| `scripts/` | `calibrate`, `make_basis`, `bench`, `chat`, `throughput`, `step_speed`, `format_speed`, `roofline`, `delay_speed`, `buffer_speed`, `kernel_race` with `race_kernels` and `fetch_kernels.sh` (published kernels, one by one), `kernel_profile` and `ncu_report` (Nsight Compute), `server_profile`, `record_spectra`, `check_against_reference`, `fidelity`, `calibrate_ranks` (costs for uneven ranks), `sampling_check` (were saved answers drawn as they should be), `direction_drift` and `direction_drift_heads` (100,000-token study), reports, `experiments.sh` |
| `docs/published_kernels.md` | links, licences and speeds of the published kernels |
| `docs/hmmt-analysis.md` | why the score on HMMT dropped, and the weighted cut |
| `docs/spec-dec.md` | guessing ahead (MTP) on low-rank states |
| `docs/kimi-linear.md` | low-rank states for Kimi Linear: how, checks, speed |
| `slurm/` | batch scripts; `env.sh` starts the server and verifies the low-rank state is active |

`artifacts/` (statistics and bases, 1.3 GB) and `results/` (raw model outputs) are not tracked.
