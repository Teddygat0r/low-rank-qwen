# Low-rank states for Kimi Linear, Kimi K3 and GLM-5.3-Flash

Sections 1 to 5 are about Kimi Linear, section 6 about [Kimi K3 and GLM-5.3-Flash](#6-kimi-k3-and-glm-53-flash).

Kimi Linear (`moonshotai/Kimi-Linear-48B-A3B-Instruct`) keeps one recurrent state of 128 x 128 numbers for each of 32
heads in 20 of its 27 layers. This is Kimi Delta Attention, KDA (arXiv 2510.26692). It is Qwen3.5's Gated DeltaNet with one
change: every key coordinate forgets at a speed of its own, not only every head. This page asks whether our low-rank states
work here too.

**Short answer: they work, but this model gains less from them than Qwen3.5.** Everything here ran on one H200 with SGLang 1.0.1;
every number names its job.

- KDA states are low-rank, though less than Qwen3.5's: rank 16 keeps 98.1% of their energy, against 99.2%.
- With ranks that average 16 the server is level with dense on 1,000 GSM8K problems (92.0% and 91.6%).
- State memory at 256 requests: 2.0 GiB instead of 10.0 GiB (float32, SGLang's default) or 5.0 GiB (bf16).
- Speed at 256 requests: 1.19x SGLang's default, but **only 1.08x SGLang with bf16 states**. The mixture of experts takes
  two thirds of every step, and we do not touch it.

## 1. Are the states low-rank?

Yes, but less than Qwen3.5's. Share of the energy (sum of squares) that the best approximation of a rank keeps, in %, mean
over all heads and the worst head in brackets, from the dense states of the running model (`scripts/state_costs.py`):

| rank | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| **Kimi Linear**, chats, 10 x 4,096 tokens | 87.9 (22) | 94.5 (36) | **98.1 (57)** | 99.6 (80) |
| Kimi Linear, worked GSM8K answers, 12 x 2,048 | 88.6 (23) | 95.1 (39) | 98.4 (61) | 99.7 (84) |
| Kimi Linear, long chats, 2 x 12,288 | 87.9 (21) | 94.4 (35) | 98.0 (55) | 99.6 (79) |
| **Qwen3.5-4B**, chats | 94.7 (49) | 97.7 (65) | **99.2 (79)** | 99.8 (90) |
| Qwen3.5-4B, worked GSM8K answers | 94.5 | 97.7 | 99.3 | 99.9 |
| Qwen3.5-4B, long chats | 94.5 | 97.6 | 99.1 | 99.8 |

(Jobs 25584 and 25561.) Long texts are no worse than short ones. 95% of the energy needs 7 directions in the median head of
Kimi Linear and 3 in Qwen's.

What the next token reads suffers more: at rank 16 the error is 0.6% of the energy of what the states put out, against 0.01% in
Qwen3.5-4B. The heads differ a lot, so ranks have to differ too. Predicted KL divergence of the next token's
distribution (how far it moves, in nats; second order, from gradients, 22 texts), for all 640 states together:

| | rank 8 everywhere | rank 16 everywhere | uneven ranks, average 12 | uneven, average 16 |
|---|---|---|---|---|
| KL | 0.0172 | 0.0096 | 0.0027 | **0.0016** |

## 2. What can be gained?

Dense server, SGLang 1.0.1 (jobs 25604 and 25662). By default states are in float32, for which SGLang has a CUDA kernel. With
`--mamba-ssm-dtype bfloat16` it falls back to its Triton kernel, and that is the faster choice:

| requests | default: tokens/s | of a step for states | bf16: tokens/s | of a step for states |
|---|---|---|---|---|
| 32 | 2,444 | 0.91 of 13.1 ms (7%) | 2,477 | not measured |
| 128 | 5,534 | not measured | 5,898 | not measured |
| 256 | 8,239 | 6.42 of 31.1 ms (21%) | 9,050 | 3.51 of 28.3 ms (12%) |

Two thirds of a step is the mixture of experts (20.5 ms at 256 requests). **So even free states would make the server only 1.26x
faster than the default at 256 requests, and 1.14x faster than bf16.** In Qwen3.5-4B the states are about half of a step at 256
requests (6.9 ms of an estimated 13.4 ms in float32, from the tables in [results.md](results.md)). SGLang also warns that it has no tuned settings
for this model's experts; faster experts would raise the share of the states.

The estimate for our format before it was built, average rank 16 in bf16, written back every 8 tokens:

| per request | dense, float32 | dense, bf16 | ours |
|---|---|---|---|
| memory | 40 MiB | 20 MiB | 8.1 MiB (7.5 for the rows, 0.6 for the decays per channel) |
| read and written per token | 80 MiB | 40 MiB | about 7.5 MiB |

Qwen3.5-4B has 768 such states and needs 0.8 ms per step for them with our CUDA kernels. Kimi Linear has 640, and the decays
add about 1.3 KiB to the 10 KiB that a state moves per token. So 0.7 to 0.9 ms instead of 6.4 ms, and a server about 1.2x faster
than the default at 256 requests, 1.14x at 128 and 1.05x at 32. Section 5 has what came out.

## 3. How it works

A token of KDA multiplies every column of the state by its own gate, `S <- (I - beta k k^T) diag(alpha) S + beta k v^T` in the
paper's layout. A low-rank state `left right^T` survives this: the gates go into `right`. But our stored rows
are only rewritten every 8 tokens, and one number per row can no longer say how much a row has decayed.

So every state keeps `D`, the product of all its gates since the last write-back, 128 numbers. A new token stores `key / D`.
A reader multiplies its query (and its key, for the delta rule) by `D` once, and then reads stored rows and buffer as they are.
The write-back multiplies `right` by `D` and sets `D` to 1. The reading itself is then the same as for Qwen3.5.

- **Range.** `key / D` grows as fast as channels forget. In float32 and bf16 a gate may be as small as e^-10 per token when the
  write-back comes every 8 tokens; smaller ones are set to that, which keeps 0.005% of something that should be gone. In
  Kimi Linear 0.1% to 5% of the gates, by layer, are smaller (down to e^-470). Every 16 tokens would allow e^-5 only, so that is refused unless
  the model has a lower bound for its gates, as Kimi K3 (-5).
- **Two copies of `D`**, used in turn: several GPU programs read a state while one writes the next `D`. This is 0.6 MiB per request.
- **int8** (`adaptive-u16-int8-w8-r16`) is built for the CUDA kernels only, and only for a write-back every 8 tokens. bf16 stays the
  default: int8 is as fast in the server and level with dense on HMMT, but 1.9 ± 2.4 points behind bf16 there (section 6). After a write-back `D` is 1, so the stored rows are plain numbers
  and those of low-rank states look like Qwen3.5's: int8 with a scale per 32 numbers, the strongest direction in bf16. In the buffer only the
  written value is int8. `key / D` stays in bf16, because under one scale for 32 numbers it would lose the slow channels next to the fast ones.
  (LeapQuant also keeps the keys of its buffer in bf16.)
- **Full-size states in int8** are stored the way of [LeapQuant](https://arxiv.org/abs/2609.38166): 4 strong directions in bf16, found anew at
  every write-back, and what they leave in int8, with a scale per line and one per key channel. The idea is theirs, the code is ours. One thing
  differs: every write-back shifts the grid that a number is rounded to by a random part of a step, another one per channel, and the reader takes the shift out
  again. Rounding to the nearest without that never lets go of a channel that fades by less than half a step per write-back: after 3,750 write-backs
  with nothing new, 1.2 times as much was left as should be, and 27 times for the gate 0.9997. Rounding at random forgets as it should, with
  twice the squared error of ours.
- **Memory in int8**: a GLM head on four GPUs takes 9,065 bytes instead of 13,312: 4,777 for the stored rows, 3,264 for the buffer, 1,024 for `D`. A
  full-size state needs 5 rows (1,360 bytes) more than its 64. The GPUs hold 56 to 59 such states each, and all make room for as many as the
  fullest one has, because SGLang's slots must be equally large everywhere.
- **Prompts** are read with dense states by SGLang's own kernel, then compressed, as for Qwen3.5.

Code: `lowrank_qwen/kda.py` (reference in PyTorch), `lowrank_qwen/sglang_kda/` (store and plug-in), and a switch `KDA` in the
CUDA kernels `decode.cu`, `fold.cu` and `fold16.cu`. Without the switch they compile to the same bytes as before. The write-back in
int8 has files of its own, `fold_kda.cu` for low-rank states and `fold_full.cu` for full-size ones, whose format is in `full_layout.h`.

## 4. Is it right?

- **Store against exact arithmetic** (`tests/test_sglang_kda.py`, 33 tests): ranks 4, 8, 16, dense and 128, 32 and 96 heads,
  with and without a gate bound of -5. Passed with the Triton kernels (job 25628) and with the CUDA kernels (job 25651).
- **Qwen3.5 as before:** its GPU tests pass (252, job 25656), and its CUDA kernels compile to the same bytes.
- **Drift from the dense model**, KL divergence of the next token in nats, 6 chats and 6 GSM8K texts of 1,024 tokens, all states
  low-rank from the first token on (`scripts/kda_fidelity.py`, job 25631):

| states | chats | GSM8K |
|---|---|---|
| dense, transformers' float32 kernel (the floor) | 0.0025 ± 0.0002 | 0.0034 ± 0.0002 |
| ours, nothing cut off (rank 128), float32 | 0.0027 ± 0.0003 | 0.0035 ± 0.0002 |
| ours, every state full size, float32 | 0.0049 ± 0.0021 | 0.0038 ± 0.0002 |
| **ours, average 16, bf16** | **0.0098 ± 0.0006** | **0.0097 ± 0.0005** |
| the same in float32 | 0.0095 ± 0.0007 | 0.0097 ± 0.0004 |
| the same, but the best cut there is, in float64 | 0.0094 ± 0.0008 | 0.0097 ± 0.0003 |
| the same, written back every 4 tokens | 0.0102 ± 0.0008 | 0.0105 ± 0.0005 |
| average 16, ranks chosen by energy | 0.0137 ± 0.0012 | 0.0132 ± 0.0006 |
| rank 16 everywhere | 0.0129 ± 0.0011 | 0.0176 ± 0.0011 |
| average 16, weighted cut | 0.0098 ± 0.0024 | 0.0085 ± 0.0003 |
| average 12, weighted cut | 0.0091 ± 0.0009 | 0.0093 ± 0.0003 |

The floor is high, probably because tiny rounding differences already change which experts a token gets (not tested). Above it, average 16 costs about 0.007.
Our kernels and bf16 cost nothing measurable, the ranks do. The weighted cut keeps what later tokens read
(`docs/hmmt-analysis.md`, section 3). It is built for the Triton write-back only.

**int8 against bf16**, both with the CUDA kernels (jobs 26900 and 26901, still with the earlier format of full-size states in int8, see below). GLM is cut to its first 6 layers here, as in section 6:

| | Kimi Linear, chats | GSM8K | GLM, first layers, chats | GSM8K |
|---|---|---|---|---|
| average 16, bf16 | 0.0097 ± 0.0009 | 0.0100 ± 0.0004 | 0.0003 | 0.0004 |
| average 16, int8 | 0.0099 ± 0.0009 | 0.0108 ± 0.0006 | 0.0004 | 0.0004 |

That test did not see a problem which HMMT saw: GLM as a whole solved 102 and 106 of 132 problems with int8, and 111 and 112 with bf16. Full-size
states, the heads that matter most, had one scale per 32 numbers then, and the error of what they read grew with the text. They now have
the format of section 3, and with it GLM solved 109 and 109 (section 6). The reason shows in the squared error of a head's output, relative to its size, in
1e-4, on the first 6 layers of GLM with the real kernels (jobs 27216, 27238, 27239 and 27242; 1,024 tokens: 2 chats and 2 GSM8K texts,
8,192: 2 chats, 16,384: one):

| full-size states | 1,024 tokens | last quarter | 8,192 tokens | last quarter | 16,384 tokens | last quarter |
|---|---:|---:|---:|---:|---:|---:|
| bf16 | 0.39 | 0.58 | 1.01 | 1.23 | 1.32 | 1.73 |
| int8, the earlier format | 11.35 | 16.07 | 24.39 | 27.27 | | |
| **int8, now** | **1.14** | **1.53** | **2.47** | **2.84** | **3.34** | **3.65** |
| LeapQuant's kernels | 0.52 | 0.77 | 1.47 | 1.90 | | |

On all 34 KDA layers of GLM, with 4 texts of 2,048 tokens, it was 0.93 for bf16, 38.4 for the earlier int8 and 1.20 for LeapQuant's kernels (job 27167).
The present format was not part of that run.

About 0.3 of what is left at 1,024 tokens comes from the written values in the buffer, which stay in int8. Heads with low-rank states lose nothing
measurable to int8: with rank 16 their error is 78.1 at 8,192 tokens, and 77.3 in bf16.

## 5. In the server

**The same answers as dense?** 64 GSM8K questions, greedy, 256 tokens, against the default dense server (`scripts/same_answers.py`):

| server | same to the end | tokens before the first difference | mean gap of log-probabilities | job |
|---|---|---|---|---|
| dense again | 64 of 64 | 100% | 0 | 25604 |
| dense, SGLang's CuteDSL kernel | 31 | 67% | 0.0055 | 25679 |
| dense, bf16 | 29 | 68% | 0.0061 | 25662 |
| **ours, every state full size, float32** | 28 | 62% | 0.0057 | 25636 |
| **ours, rank 128, float32** | 33 | 71% | 0.0054 | 25637 |
| ours, average 16, bf16 | 15 | 55% | 0.0100 | 25654 |
| ours, average 12, weighted, bf16 | 15 | 49% | 0.0109 | 25665 |

With nothing cut off, ours differs from dense as much as two dense kernels of SGLang differ from each other. So that is rounding.

**GSM8K**, same server version, greedy:

| server | 200 problems | 1,000 problems | against dense, same problems | jobs |
|---|---|---|---|---|
| dense, float32 | 94.0% | 91.6% | | 25604, 25661 |
| ours, every state full size, float32 | 94.0% | | | 25636 |
| **ours, average 16, bf16** | 97.0% | **92.0%** | +0.4 ± 0.6 points | 25654, 25663 |
| ours, average 12, weighted, bf16 | | 92.3% | +0.7 ± 0.7 points | 25665 |

**Speed**, prompts of 128 tokens, average 16 in bf16, written back every 8 tokens, CUDA kernels (job 25654):

| requests | ours, tokens/s | against the default | against dense bf16 |
|---|---|---|---|
| 32 | 2,567 | 1.05x | 1.04x |
| 128 | 6,184 | 1.12x | 1.05x |
| 256 | 9,781 | **1.19x** | **1.08x** |

At 256 requests our states take 0.96 ms of a step: 0.73 for reading and 0.23 for the write-back.

**Kernels alone**, ms per token for all 20 layers, random inputs (`scripts/kda_speed.py`, job 25655):

| requests | 8 | 32 | 128 | 256 |
|---|---|---|---|---|
| SGLang default, float32 | 0.347 | 0.907 | 3.24 | 6.22 |
| SGLang, bf16 | 0.144 | 0.467 | 1.64 | 3.17 |
| SGLang CuteDSL, float32 | 0.274 | 1.20 | 4.41 | 8.62 |
| **ours, average 16, bf16** | **0.082** | **0.160** | **0.487** | **0.842** |

## 6. Kimi K3 and GLM-5.3-Flash

Both use KDA too, with a lower bound of -5 for the gates:

| | layers with states | heads | states per chat: 32-bit | 16-bit | ours, average 16 |
|---|---:|---:|---:|---:|---:|
| Kimi K3, K3.1 Pro | 69 of 93 | 96 | 414 MiB | 207 MiB | 84 MiB |
| GLM-5.3-Flash | 34 of 45 | 64 | 136 MiB | 68 MiB | 28 MiB |

(Computed from the configurations. K3.1 Pro has the same layers as K3, but its full-attention layers read only the 2,048 best
tokens.)

**Measuring ranks one layer at a time** (`lowrank_qwen/layerwise.py`). K3 has 1.6 TB of weights and does not fit on eight H200. So all
texts go through layer 0, then layer 1, and so on; what goes into every layer waits in main memory. Then the gradients come back the same
way, from the last layer to the first. The weights are read twice, and one GPU holds one layer. On Kimi Linear, which does
fit on one GPU, this gives nearly the ranks of section 1 (83% of the states get the same one, from 8 texts instead of 22).

- GLM's layers are those of transformers. Kimi's are our own, after the code in K3's repository.
- K3.1's full-attention layers read all tokens here instead of the best 2,048. Up to that length it is the same. Ranks for K3.1 were
  never measured.

**Checks of the code**

- Tiny random models of both families: logits and gradients equal those of transformers (`tests/test_layerwise.py`).
- Kimi Linear, whole: KL 0.0027 against transformers, no more than the rounding floor of section 4 (job 26757).
- The cut K3 and GLM against SGLang's dense server, an independent implementation: KL 0.0009 and 0.0005 (jobs 26764, 26773). For
  servers K3 was also cut to 64 of its 896 experts per layer, because SGLang unpacks them to 16 bits.

**Drift on the first layers**, KL divergence of the next token in nats, against the same cut model with dense states. The weights are the
real ones: 5 layers of K3 (4 with states) and 6 of GLM (5 with states). The head reads what comes out after these layers, so the
text is nonsense, but the states are those that the whole model has there.

| | K3 | GLM-5.3-Flash |
|---|---:|---:|
| ours, average 16 | **0.0088 ± 0.0002** | **0.0004 ± 0.0000** |
| ours, average 12 | 0.0142 ± 0.0004 | 0.0006 ± 0.0000 |
| rank 16 everywhere | 0.1185 ± 0.0101 | 0.0020 ± 0.0001 |

(`calibrate --check`, 8 texts of 2,048 tokens, the best cut there is, ranks from 8 other texts; jobs 26762 and 26758.) So K3 needs uneven ranks. The
real kernels in bf16 (Triton) lose no more than the best cut: 0.0078 against 0.0078 for K3, 0.0003 against 0.0003 for GLM (4 texts of 512 tokens).

**In the server**, 64 prompts, 48 tokens each, average 16, CUDA kernels. KL of the next token against SGLang's dense 32-bit server, up to
the first word that differs:

| | K3 | GLM-5.3-Flash |
|---|---:|---:|
| SGLang, 16-bit states | 0.0006 | 0.0003 |
| ours, one GPU | 0.0018 | 0.0005 |
| ours, heads split over two GPUs | 0.0017 | 0.0005 |
| SGLang, 16-bit states, two GPUs | 0.0007 | 0.0006 |

(Jobs 26763, 26767 and 26765.) Replaying 13 whole answers of K3 through the dense model gives 0.0027 for ours on one GPU and 0.0030 on two, against 0.0009 to
0.0010 for SGLang's dense servers (job 26772). For GLM it is 0.00060 and 0.00030, against 0.00045 to 0.00048 (job 26773).

**Two problems of SGLang 1.0.1.** On several H100 or H200 it compiles a kernel for exchanging data that lacks an include, and stops, with
or without our states; `lowrank_qwen.serve` works around it. The first start with GLM compiles DeepGEMM kernels, which took about ten minutes.

**The whole GLM-5.3-Flash**, on four H200. Ranks from 12 texts of 4,096 tokens took 78 minutes on one GPU, with `--check` (job 26814).

| | dense, 32-bit | ours, bf16 | ours, int8 | int8, the earlier format |
|---|---:|---:|---:|---:|
| HMMT February 2026, right of 132 (33 problems, 4 answers each, at most 81,920 tokens) | 108, 107 | **111, 112** | **109, 109** | 102, 106 |
| cut off at the limit | 21, 25 | 15, 15 | 21, 18 | 26, 21 |
| tokens per answer | 32,559, 34,070 | 28,039, 27,036 | 29,291, 26,950 | 30,006, 28,723 |
| states per chat | 136 MiB | 28 MiB | 19 MiB | 18 MiB |

(Average 16. Jobs 26821, 26829 and 26834; 27288; 27137; 27247 and 27248; 26982 and 27136.) Paired by problem, in points: bf16 against dense +3.0 ± 2.5, int8 against
dense +1.1 ± 2.3, int8 against bf16 -1.9 ± 2.4, int8 against its earlier format +3.8 ± 1.8. So no loss against dense is seen, but with two runs each
a loss of a few points could hide. GSM8K, greedy, 200 problems: 196 to 199 right for all of them.

KL is a poor test for this model. `--check` gives 0.227 ± 0.042 at average 16, 0.284 at average 12 and 0.371 with rank 16 everywhere, far more
than on the first layers. But random changes the size of a rounding error, on dense states, already give about 0.135, and the loss on the text does
not rise (2.22 for ours, 2.26 for dense; 4 texts, job 26827). A likely reason is that tiny changes make the model choose other experts; not tested.

**Speed of the kernels alone**, ms per token for all KDA layers that one GPU holds, random inputs (`scripts/kda_speed.py`, job 26850). For K3 the sizes
of our states are those of its first 4 KDA layers, repeated.

| chats | 8 | 32 | 128 | 256 |
|---|---:|---:|---:|---:|
| GLM on four GPUs, SGLang 32-bit | 0.206 | 0.634 | 2.365 | 4.686 |
| SGLang 16-bit | 0.188 | 0.455 | 1.433 | 2.698 |
| **ours, average 16** | **0.112** | **0.174** | **0.418** | **0.706** |
| K3 on eight GPUs, SGLang 32-bit | 0.359 | 1.021 | 3.668 | 7.202 |
| SGLang 16-bit | 0.351 | 0.618 | 2.214 | 4.211 |
| **ours, average 16** | **0.220** | **0.317** | **0.673** | **1.120** |

**int8 against bf16**, ms per token, our kernels alone (job 27226):

| chats | 8 | 32 | 128 | 256 | states per chat |
|---|---:|---:|---:|---:|---:|
| GLM on four GPUs, bf16 | 0.112 | 0.174 | 0.417 | 0.710 | 28 MiB |
| GLM, int8 | 0.123 | 0.189 | 0.433 | 0.757 | 19 MiB |
| K3 on eight GPUs, bf16 | 0.221 | 0.318 | 0.674 | 1.123 | 84 MiB |
| K3, int8 | 0.248 | 0.355 | 0.709 | 1.241 | 57 MiB |
| Kimi Linear on one GPU, bf16 | 0.079 | 0.154 | 0.436 | 0.781 | 8.1 MiB |
| Kimi Linear, int8 | 0.085 | 0.159 | 0.436 | 0.759 | 5.5 MiB |

So int8 saves a third of the memory, not time: it is between 3% faster and 12% slower. Its write-back takes 1.2 to 1.8 times as long:
that of full-size states 3.7 times (job 27230), because their strong directions are found anew. Reading is up to 13% faster than in bf16 with many chats,
and up to 9% slower with 8.

**LeapQuant's own KDA kernels** (version 2.1, 8-bit states of full size, written back every 16 tokens), timed the same way (job 26855), take 2.5 to 3.1 times as long as ours in
bf16. Against ours in int8, from job 27226, it is 2.5 to 2.8 times for GLM, 2.5 to 2.8 for K3 and 2.5 to 2.7 for Kimi Linear:

| chats | 8 | 32 | 128 | 256 |
|---|---:|---:|---:|---:|
| GLM on four GPUs | 0.348 | 0.523 | 1.144 | 1.923 |
| K3 on eight GPUs | 0.688 | 0.928 | 1.901 | 3.153 |
| Kimi Linear on one GPU | 0.230 | 0.415 | 1.101 | 1.987 |

SGLang also has a fused kernel for these models, in 32 bits, which does the convolution before the states and the norm after them as well. It takes 0.292,
0.827, 2.983 and 5.840 ms for GLM; ours with these two steps takes 0.228, 0.329, 0.737 and 1.217. SGLang uses it for GLM below 128 chats here.

**Speed of the whole server**, GLM on four H200, prompts of 128 tokens, tokens/s while decoding (job 26851):

| chats | dense, 32-bit (default) | dense, 16-bit | ours, average 16 | against the default | against 16-bit |
|---:|---:|---:|---:|---:|---:|
| 8 | 913 | 908 | 907 | 0.99x | 1.00x |
| 32 | 2,034 | 2,064 | 2,095 | 1.03x | 1.02x |
| 64 | 3,212 | 3,293 | 3,384 | 1.05x | 1.03x |
| 128 | 5,117 | 5,320 | 5,567 | 1.09x | 1.05x |
| 256 | 7,815 | 8,380 | 8,959 | **1.15x** | **1.07x** |

The gain is small because the states are a small part of a step. At 256 chats a recorded step takes 33.6 ms with dense 32-bit states: 4.6 for the
states and 18.9 for the experts. With ours it takes 29.4: 0.7 for the states, 18.9 for the experts (`scripts/server_profile.py`, first GPU).

**With 512 chats** the states weigh more. The official checkpoint (its weights are FP8) and NVIDIA's NVFP4 one (about 95% of the weights in 4 bits), four H200, tokens/s:

| checkpoint | chats | dense, 32-bit (default) | dense, 16-bit | ours, bf16 | ours, int8 | job |
|---|---:|---:|---:|---:|---:|---|
| official | 256 | 7,855 | 8,408 | 8,996 | | 26858 |
| official | 512 | 11,568 | 12,763 | **13,962** | | 26858 |
| official | 256 | | | 8,969 | 8,979 | 27249 |
| official | 512 | | | 13,931 | **13,989** | 27249 |
| NVFP4 | 256 | 6,932 | 7,438 | 8,034 | | 26866 |
| NVFP4 | 512 | 10,317 | 11,344 | **12,415** | | 26866 |

So ours is 1.21x the default and 1.09x to 1.10x SGLang with 16-bit states at 512 chats, and int8 is as fast as bf16. A recorded step at 512 chats takes 44.5 ms by default, 9.3 of
them for the states; 40.3 and 5.4 with 16-bit states; 36.4 and 1.4 with ours in bf16 (job 26858). In int8 it
takes 36.6, and the states 1.4 again: 0.91 for reading and 0.51 for the write-back (job 27289, where the default took 44.3 and 9.3).

**A bug this run found.** On several GPUs with uneven ranks the server froze within minutes, as soon as tokens were drawn at random. After a
prompt we rounded the states with PyTorch's shared random numbers, from which SGLang also draws the tokens. Every GPU has heads of other sizes, so each
used up another amount of them, the GPUs drew different tokens, and then waited for each other forever. Rounding now has random
numbers of its own (`adaptive.rounding_generator`). One GPU, or greedy answers, never had the problem.

**Not known**: how the later layers of K3 behave, how the drift adds up over its 69 layers, and whether its answers stay right. That takes a
machine that holds the whole model.

## Not done, not known

- **Little beyond GSM8K**, and only short prompts. Two runs of HMMT February 2026 (at most 32,768 tokens, ranks from `calibrate`): dense 39 and 36 of 132,
  ours 32 and 37, so -2.3 ± 3.4 points. This model is weak there: about two thirds of its answers run into the limit, with or without our
  states, mostly in loops. No coding benchmark was run.
- **Average 12 with weighted cuts** looks as good as average 16. Its write-back is not in the CUDA kernels, so it has no speed yet.
- **Kimi K3** ran only cut to its first layers (section 6).
- **int8** in its present form ran as a whole only with GLM. For Kimi Linear and K3 only the kernels were timed and tested.
- **Not built**: speculative decoding, reuse of prompts (the server needs `--disable-radix-cache`).
- SGLang's buffered states (ReplaySSM) and its Helion kernel (not installed) were not timed.
- The ranks come from 10 chats and 12 worked GSM8K answers of the training split. GSM8K is thus the friendliest test for them.

## Repeat it

```
export MODEL=moonshotai/Kimi-Linear-48B-A3B-Instruct MEM_FRACTION=0.85
sbatch --time=00:25:00 slurm/python.sbatch scripts/state_costs.py --save    # ranks and weights, 16 min
LOWRANK_QWEN_CUDA=decode,fold sbatch --time=00:15:00 slurm/serve.sbatch adaptive-u16-bf16-w8-r16 \
    'scripts/same_answers.py ask --label ours --log-probs gsm8k:64x256' 'scripts/bench.py --label ours gsm8k:1000' \
    'scripts/throughput.py --label ours'
```

`LOWRANK_QWEN_WEIGHTED=1` with `adaptive-u12-bf16-w8-r16` is the weighted cut.
