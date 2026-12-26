# Low-rank states for Kimi Linear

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
- **int8 is not built.** Under one scale for 32 numbers, `key / D` would lose the slow channels next to the fast ones.
- **Prompts** are read with dense states by SGLang's own kernel, then compressed, as for Qwen3.5.

Code: `lowrank_qwen/kda.py` (reference in PyTorch), `lowrank_qwen/sglang_kda/` (store and plug-in), and a switch `KDA` in the
CUDA kernels `decode.cu`, `fold.cu` and `fold16.cu`. Without the switch they compile to the same bytes as before.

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

## Not done, not known

- **Only GSM8K** and short prompts. Long answers and hard problems (HMMT, LiveCodeBench) are where low ranks hurt Qwen3.5 first. The
  drift here is about 0.007 above the floor, so they should be tested before anyone relies on this.
- **Average 12 with weighted cuts** looks as good as average 16. Its write-back is not in the CUDA kernels, so it has no speed yet.
- **Kimi K3** was not run. The store is tested with its 96 heads and its gate bound of -5 on random inputs only.
- **Not built**: int8, speculative decoding, reuse of prompts (the server needs `--disable-radix-cache`).
- SGLang's buffered states (ReplaySSM) and its Helion kernel (not installed) were not timed.
- The ranks come from 10 chats and 12 worked GSM8K answers of the training split. GSM8K is thus the friendliest test for them.

## Repeat it

```
export MODEL=moonshotai/Kimi-Linear-48B-A3B-Instruct MEM_FRACTION=0.85
sbatch -p background --time=00:25:00 slurm/python.sbatch scripts/state_costs.py --save    # ranks and weights, 16 min
LOWRANK_QWEN_CUDA=decode,fold sbatch -p background --time=00:15:00 slurm/serve.sbatch adaptive-u16-rebasis-bf16-w8-r16 \
    'scripts/same_answers.py ask --label ours --log-probs gsm8k:64x256' 'scripts/bench.py --label ours gsm8k:1000' \
    'scripts/throughput.py --label ours'
```

`LOWRANK_QWEN_WEIGHTED=1` with `adaptive-u12-rebasis-bf16-w8-r16` is the weighted cut.
