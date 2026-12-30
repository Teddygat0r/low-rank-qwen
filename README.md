# low-rank-qwen

**Faster decoding with much smaller states for Qwen3.5 and GLM-5.3-Flash**, as a drop-in [SGLang](https://github.com/sgl-project/sglang)
server. Kimi K3 and Kimi Linear work too, after a measurement.

| model | many chats at once, against SGLang as shipped | state memory per chat |
|---|---|---|
| Qwen3.5-4B, one H200 | **1.8x** the tokens per second (256 chats) | 48 → 5 MiB, **9.6x smaller** |
| GLM-5.3-Flash, four H200 | **1.2x** the tokens per second (512 chats) | 136 → 19 MiB, **7.2x smaller** (8-bit; 28 MiB by default) |

On long competition problems (HMMT) we measure no loss of right answers ([tests and their limits](#what-was-tested)). With only a few chats
the speed is about the same as SGLang's.

## Quick start

You need Linux on x86-64, an NVIDIA H100 or H200 with a driver for CUDA 13, `gcc`, and [uv](https://docs.astral.sh/uv/).

**1. Install**

```bash
git clone https://github.com/Teddygat0r/low-rank-qwen && cd low-rank-qwen
uv sync
```

**2. Start a server.** It is ready after a few minutes, when the log says `The server is fired up and ready to roll!`

```bash
uv run python -m lowrank_qwen.serve --model-path Qwen/Qwen3.5-4B --port 30000
```

**3. Ask it something**, from another terminal. It speaks the OpenAI API, so your existing client works too: set its base URL to
`http://localhost:30000/v1`.

```bash
curl http://localhost:30000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen/Qwen3.5-4B",
  "messages": [{"role": "user", "content": "What is 17 * 23?"}]
}'
```

### Which command for which model?

| model | command |
|---|---|
| Qwen3.5-4B, 9B | `uv run python -m lowrank_qwen.serve --model-path Qwen/Qwen3.5-9B` |
| GLM-5.3-Flash (four H200) | `uv run python -m lowrank_qwen.serve --model-path zai-org/GLM-5.3-Flash --tp-size 4` |
| the same, smallest states | add `--state adaptive-u16-int8-w8-r16` |
| another Qwen3.5, or your fine-tuned one | [measure it once](#your-own-model) (4 to 12 minutes), then serve |
| Kimi K3, Kimi Linear | [measure it once](#kimi-k3-and-glm-53-flash) (hours for K3), then serve |
| Qwen3.5 on another GPU | add `--state adaptive-u16-bf16` (slower, tested on an H200 only) |

Every option that `lowrank_qwen.serve` does not know goes to `sglang.launch_server`, so your usual SGLang options work. Not supported: reuse of
prompts that share a beginning ([all limits](#limits)).

- **For more than 512 chats at once, add `--cuda-graph-max-bs-decode` with your number.** SGLang records its decoding steps in
  advance, and with more chats than recorded ours falls to less than half of its speed. The launcher has it record up to 512
  chats, unless your options say otherwise.
- For Qwen3.5 with 128 chats or more, or with long prompts, add `--decode-attention-backend flashinfer`. It made decoding up to 1.15x faster.
- The first start of GLM takes longer, about ten minutes more, because SGLang compiles kernels for it.
- To see that our states are in use, look for `State format: adaptive-...` at the top of the log.
- `uv run pytest` checks the installation: 1 minute, or 15 and more with a GPU, where it also checks the kernels.

## What is this?

Three quarters of Qwen3.5's layers are Gated DeltaNet layers, a kind of linear attention; Kimi and GLM have a relative of it. They keep a fixed-size
memory, the *recurrent state*, instead of a growing key-value cache: 48 MiB per chat on Qwen3.5-4B and 9B, all of it
read and written for every token. This repository stores each state as two thin matrices (a *low-rank* form) that follow
the chat as it is decoded.

| Qwen3.5-4B on one H200 | state per chat | HMMT: right of 132, two runs | tokens/s, 1 chat | 32 chats | 256 chats |
|---|---:|---:|---:|---:|---:|
| SGLang as shipped (32-bit states) | 48 MiB | 84 / 84 | 320 | 7,205 | 19,550 |
| SGLang, 16-bit states, FlashInfer kernel | 24 MiB | **63 / 67** | 326 | 8,059 | 25,746 |
| LeapQuant (8-bit states) | 20 MiB | 83 / 83 | 301 | 8,105 | 29,393 |
| **ours, the default** | **5.0 MiB** | 82 / 81 | 324 | **9,064** | **36,028** |

**Watch out for uncompressed 16-bit states**: they are faster, and short tests such as GSM8K look fine, but on HMMT they lose about 15
points on the 4B and on the 9B ([below](#what-was-tested)). With 32-bit states SGLang's own buffer (`--enable-linear-replayssm`) gives 1.15
times the speed of the first row at 256 chats, and less than the first row at 32.

Tokens per second of all chats together, prompts of 128 tokens, SGLang 1.0.1, median of 4 runs. **The lead shrinks with
long prompts**, because the attention layers then take most of the time: with 16,000 prompt tokens ours is 1.07 times as fast
as the second row at 32 chats and 1.06 times at 128.

## State formats

`--state` picks the format:

| `--state` | what it does | state per chat (4B, 9B) | models | GPU |
|---|---|---:|---|---|
| `adaptive-u16-int8-w8-r16` | **default**: rank 16 on average, 8-bit numbers, written back every 8 tokens | 5.0 MiB | 4B, 9B, [your own](#your-own-model) | H100, H200 |
| `adaptive-u20-int8-w8-r16` | the same with rank 20 on average: not measurably better on HMMT | 5.8 MiB | the same | H100, H200 |
| `adaptive-u16-int8-w12-r16` | the default if you turn on [MTP](#limits): written back about every 9 tokens | 5.8 MiB | the same | H100, H200 |
| `adaptive-u16-bf16` | rank 16 on average, 16-bit numbers, written back at every token: slower (28,116 tokens/s at 256 chats) | 6 MiB | the same | any, tested on H200 |
| `adaptive-r16-bf16` | rank 16 for every state, needs no measured ranks; 2.4 ± 3.5 points below uncompressed on HMMT | 6 MiB | any Qwen3.5 with Gated DeltaNet layers | any, tested on H200 |

*Rank 16 on average* means that every state gets the rank it needs: 4, 8 or 16, and the most demanding ones stay
uncompressed. The ranks for the 4B and the 9B come with the package.

## Kimi K3 and GLM-5.3-Flash

The ranks for GLM-5.3-Flash come with the package. For Kimi K3 and Kimi Linear, measure them first:

```bash
uv run python -m lowrank_qwen.calibrate --model-path moonshotai/Kimi-K3 --out ranks.pt --check --trust-remote-code
uv run python -m lowrank_qwen.serve     --model-path moonshotai/Kimi-K3 --ranks ranks.pt --trust-remote-code
```

Kimi needs `--trust-remote-code` in both, because its tokenizer is Python code in the model's repository. Kimi K3.1 Pro has the same layers
as K3 and is accepted too, but we have not run it. The same two commands measure a fine-tuned GLM.

- **Try it first on a few layers**: `--layers 5` takes minutes instead of hours and reads only the first files. Its ranks are for
  a model cut the same way (`scripts/cut_model.py`), not for the whole one.
- **`--check`** then compares low-rank with uncompressed states on other texts and prints how far the next-word probabilities
  move (KL divergence, 0 = not at all).
- **What measuring needs**: one GPU even for K3, because the model is read from disk one layer at a time; tested on an H200 (K3 used 82 GiB of it), the weights on disk (K3 1.6 TB, GLM 330 GB), and about 170 GiB
  of main memory for K3 or 150 for GLM. With the default 24 texts, expect about 5 hours for K3 and 2 for GLM. That is
  extrapolated from the first layers; `--count 8` takes roughly a third.
- The states are kept in 16-bit numbers (`adaptive-u16-bf16-w8-r16`): 84 MiB per chat for K3 instead of 414,
  and 28 MiB for GLM instead of 136. `--state adaptive-u16-int8-w8-r16` keeps them in 8-bit numbers, 57 and 19 MiB. Both are equally
  fast in the server. Guessing ahead is not built for these models.
- **GLM as a whole** solves 111 and 112 of 132 hard math problems (HMMT) with our 16-bit states, 109 and 109 with the 8-bit ones, and 108
  with uncompressed ones (one run): no loss seen, but with so few runs a loss of a few points could hide.
- **GLM's speed** on four H200 with 512 chats: about 14,000 tokens/s with either, 21% more than SGLang's default and 9 to 10% more than SGLang with
  16-bit states. With 256 chats it is 15% more than the default, with 8 chats nothing.
- **K3 is tested only on its first 5 layers**, with the real weights: the KL divergence is 0.009 nats per token (0.12 with rank 16
  everywhere). No benchmark, so run one before you rely on it. [docs/kimi-linear.md](docs/kimi-linear.md#6-kimi-k3-and-glm-53-flash) has the details.
- **Serving all of K3 takes many GPUs.** On an H200, SGLang 1.0.1 unpacks K3's 4-bit experts to 16 bits, 55 GiB per layer. GLM runs on
  four H200.
- From Python: `lowrank_qwen.calibrate.calibrate(model_path, layers=5)`, then `check(model_path, path)`.

## Your own model

For another Qwen3.5, or a fine-tuned one, measure it once on a GPU (4 minutes for the 0.8B, 6 for the 4B, 12 for the 27B on an
H200):

```bash
uv run python -m lowrank_qwen.calibrate --model-path my-org/my-qwen3.5 --out my-ranks.pt
uv run python -m lowrank_qwen.serve --model-path my-org/my-qwen3.5 --ranks my-ranks.pt
```

- It works for dense models with the architecture of Qwen3.5 (`qwen3_5_text`), at any size. Mixture-of-experts models
  such as 35B-A3B are refused. For Qwen4-35B-A3B use `scripts/calibrate_ranks.py` ([how](docs/results.md#uneven-ranks)).
- The file holds what every state costs at every rank. The server picks the ranks from it, so the same file serves every
  average rank and every `-w` setting.
- By default it reads 24 texts: long chats and worked math problems. With `--texts my-texts.jsonl` it reads yours, one
  `{"text": ...}` per line. Use texts like those the model will serve: ranks chosen on chats alone do clearly worse on math.
- From Python: `lowrank_qwen.calibrate.calibrate(model_path, texts)` returns the path of the file.
- These ranks are untested ranks: run a benchmark with long answers before you rely on them.

## How it works

- A 128 x 128 state is kept as `L R^T`, with `L` and `R` 128 x `r` and the columns of `R` orthonormal (at right angles and of
  length 1).
- Reading the state is exact. New tokens wait in a small buffer. Every 8 tokens they are added to the state, which is
  then cut back to about its `r` strongest directions in one go, by elimination and a few rounds of subspace iteration. The formats
  written back at every token drop the one weakest direction instead, as [ReBasis](#related-work) does.
- A prompt runs on uncompressed states, which are compressed at its end, or after every 8,192 tokens if it is longer.

[docs/writeup.md](docs/writeup.md) explains the idea step by step, with figures.

## What was tested

**HMMT**, competition problems with answers of up to 81,920 tokens. How many answers were right, and how many were
unfinished at the limit. "/" separates runs, and the 16-bit column is SGLang's own kernel:

| | answers | uncompressed, 32-bit | uncompressed, 16-bit | rank 16 on average (default) | rank 20 on average |
|---|---:|---:|---:|---:|---:|
| 9B, HMMT 2026: right | 132 | 93 / 91 | 73 / 72 | 94 / 92 | 95 / 96 |
| unfinished | | 20 / 20 | 55 / 56 | 17 / 21 | 21 / 21 |
| 9B, HMMT 2025: right | 120 | 96 / 95 | not run | 95 / 97 | 95 / 98 |
| unfinished | | 11 / 15 | | 16 / 18 | 17 / 16 |
| 4B, HMMT 2026: right | 132 | 84 / 84 | 65 / 64 | 84 / 78 / 82 / 81 | 86 / 83 / 88 / 86 |
| unfinished | | 18 / 28 | 65 / 62 | 27 / 27 / 24 / 29 | 28 / 35 / 26 / 30 |

- **Right answers: level with uncompressed 32-bit states.** The difference is +0.6 ± 3.7 points on the 9B (both years) and -1.2 ± 2.9
  on the 4B (95% intervals; on the 4B over three versions of ours, without the last two runs above, which came later).
  **A loss of a few points cannot be ruled out.**
- **Unfinished answers: about 4 points more on the 4B** (4.0 ± 3.4), and rank 20 does not change that. On the 9B we measure no
  difference.
- **Uncompressed 16-bit states lose 14.9 ± 8.8 points** over both models. We have not tested this on other models or servers.
- **LeapQuant's 8-bit states are as accurate as 32-bit ones**: -0.3 ± 2.5 points over both models, with 83 / 83 right on the 4B and
  92 / 93 on the 9B. Against it, ours saves memory and time, not errors.
- **Code** (LiveCodeBench, 131 problems, 9B): the default solves 88 and 83, uncompressed 82 to 90 in four runs.
- **Short math** (GSM8K, 1,000 problems): 919 to 933 on the 4B in eight runs, uncompressed 919 to 922 in three; 946 on the 9B,
  uncompressed 952, one run each. The differences are within chance, and this test only shows big problems.
- **Copying long text word for word is a known weak spot.** Where a chat repeats earlier text and the uncompressed model
  is over 90% sure of the next token, ours prefers another one 11 (4B) to 18 (9B) times in 1,000.
- **Lower ranks lose**: an average of 8 loses 10 points on HMMT, and so does a cheaper rule for dropping directions.

**Other models** need [ranks of their own](#your-own-model), which the package does not bring, except for GLM-5.3-Flash. We measured them for these:

| | state per chat | uncompressed | right answers, against uncompressed |
|---|---:|---:|---|
| Qwen3.5-27B | 14.9 MiB | 144 MiB | HMMT 2026: 109 / 108 against 112 / 111 of 132, with 11 / 11 against 7 / 8 unfinished |
| Qwen4-35B-A3B | 6.2 MiB | 60 MiB | HMMT 2026: 109 / 110 against 118 / 109 of 132, with 14 / 13 against 9 / 12 unfinished; GSM8K: 966 against 968 with uncompressed 16-bit states |
| Kimi Linear 48B (16-bit) | 8.1 MiB | 40 MiB | GSM8K only: 920 against 916 |

[docs/results.md](docs/results.md) has every experiment, the comparison with other methods, and how to repeat it.

## Limits

- **Guessing ahead (MTP, speculative decoding) is off by default and experimental.** It makes the 4B about twice as fast at up to
  32 chats, but slower at 256. With it the 4B solves as many HMMT problems as without (83 / 86 / 85 / 81 of 132). We ran HMMT with this
  setup on the 4B only. [docs/spec-dec.md](docs/spec-dec.md) has the numbers and the flags.
- No reuse of prompts that share a beginning (the launcher passes `--disable-radix-cache`).
- Every chat still has an uncompressed state while its prompt is processed.
- Over the 4B, 9B, 27B and Qwen4, ours solves 1.7 ± 2.9 points fewer HMMT problems than uncompressed states: within chance, but a small
  loss is possible. Kimi Linear and GLM-5.3-Flash had one or two runs of it each, Kimi K3
  [none](#kimi-k3-and-glm-53-flash).
- Tested on math, code and long chats, in English. In texts of 64,000 tokens the 4B finds and counts things as well as uncompressed
  ([RULER](docs/results.md#long-texts-ruler)), but that is an easy test. Understanding long documents, and other languages, are untested.
- The batch scripts in `slurm/` ask Slurm for one GPU and nothing else. Choose a partition with `export SBATCH_PARTITION=...`; other
  settings of your cluster, such as `HF_HOME`, go into `slurm/local.sh`, which every job reads if it exists.

## Related work

**The core idea is not new.** [ReBasis](https://arxiv.org/abs/2612.27979) (December 2026) published it before us: it also
keeps a low-rank state per request and updates it at every token. Its authors have released no code that we know of. We found
it after building our first version, and rebuilt its rule for which direction to drop at every token. The default format does
not use that rule: it cuts 8 tokens at once, in its own way. New here are, as far as we know, choosing uneven ranks by their effect on
the model's output, and the repair that makes the rule of ReBasis work in 16-bit numbers. Also compared: [SPARE](https://arxiv.org/abs/2611.07552) (one fixed basis),
[SinkState](https://arxiv.org/abs/2611.14246), [FastRebase](https://arxiv.org/abs/2612.28739) (both rebuilt from their
papers; they collect tokens in a buffer too) and [LeapQuant](https://arxiv.org/abs/2609.38166) (its authors' kernels).

## License

[MIT](LICENSE). SGLang and LeapQuant are installed separately and keep their own license, Apache-2.0.
