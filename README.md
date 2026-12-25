# low-rank-qwen

Smaller recurrent states for **Qwen3.5**, served with [SGLang](https://github.com/sgl-project/sglang).

Three quarters of Qwen3.5's layers are Gated DeltaNet layers, a kind of linear attention. They keep a fixed-size
memory, the *recurrent state*, instead of a growing key-value cache: 48 MiB per request on Qwen3.5-4B, all of it read
and written for every token. This repository stores each state as two thin matrices (a *low-rank* form) that follow the
request as it is decoded. The states get 8 times smaller and decoding up to 1.5 times faster.

| Qwen3.5-4B on one H200 | state per request | tokens/s, batch 32 | tokens/s, batch 256 | GSM8K |
|---|---:|---:|---:|---:|
| dense (SGLang's default) | 48 MiB | 7173 | 18997 | 91.9% |
| dense, bf16 | 24 MiB | 7913 | 24297 | |
| dense, bf16, SGLang's buffered updates | 24 MiB + buffer | 7209 | 25319 | |
| LeapQuant (8-bit states) | 20 MiB | 8149 | 28737 | 92.2% |
| **ours, `adaptive-u16-rebasis-bf16` (default)** | **6 MiB** | 7100 | 28116 | 92.8% |
| ours, `adaptive-u16-rebasis-bf16-w8` (loses on very long answers) | 9 MiB | **8483** | **30612** | 91.0% |

One run each, SGLang 1.0.1; GSM8K has 1,000 problems, so differences below about 2 points are noise. bf16 is the 16-bit
number format bfloat16.

## Install

You need Linux on x86-64, an NVIDIA GPU with a driver for CUDA 13, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Teddygat0r/low-rank-qwen && cd low-rank-qwen
uv sync            # Python 3.12, SGLang 1.0.1, torch 2.15.0 (CUDA 13.4), transformers 5.19.0
uv run pytest      # with a GPU this also checks the kernels against a PyTorch reference
```

## Use

```bash
uv run python -m lowrank_qwen.serve --model-path Qwen/Qwen3.5-4B --port 30000
```

This is a normal SGLang server. Options it does not know go to `sglang.launch_server`, and `--state` picks the format:

| `--state` | what it does | models |
|---|---|---|
| `adaptive-u16-rebasis-bf16` | default: uneven ranks, 16 on average | 4B, 9B, [your own](#your-own-model) |
| `adaptive-u16-rebasis-bf16-w8` | the same, cut back every 8 tokens only: faster, but worse on very long answers | the same |
| `adaptive-r16-rebasis-bf16` | rank 16 for every state, needs no calibration | any Qwen3.5 with Gated DeltaNet layers |

*Uneven* means that every state gets the rank it needs, and the most demanding ones stay dense. The measurements for
that come with the package for the 4B and the 9B.

### Your own model

For another model, or a fine-tuned one, measure it once on a GPU (4 minutes for the 0.8B, 6 for the 4B, 12 for the 27B on an
H200):

```bash
uv run python -m lowrank_qwen.calibrate --model-path my-org/my-qwen3.5 --out my-ranks.pt
uv run python -m lowrank_qwen.serve --model-path my-org/my-qwen3.5 --ranks my-ranks.pt
```

- It works for dense models with the architecture of Qwen3.5 (`qwen3_5_text`), at any size. Mixture-of-experts models
  such as 35B-A3B are refused.
- The file holds what every state costs at every rank. The server picks the ranks from it, so the same file serves every
  average rank and every `-w` setting.
- By default it reads 24 texts: long chats and worked math problems. With `--texts my-texts.jsonl` it reads yours, one
  `{"text": ...}` per line. Use texts like those the model will serve: ranks chosen on chats alone do clearly worse on math.
- From Python: `lowrank_qwen.calibrate.calibrate(model_path, texts)` returns the path of the file.

## How it works

- A 128 x 128 state is kept as `L R^T`, with `L` and `R` 128 x `r` and the columns of `R` orthonormal.
- Reading the state and adding a token are exact. Then the weakest direction is dropped, so that the rank stays `r`. The
  rule for that is the one of ReBasis, rebuilt from the paper. In bf16 we also repair one column of `R` per token;
  without that, some states end in NaN.
- With `-w8`, tokens wait in a small buffer and are folded into the state 8 at a time.
- A prompt runs on dense states, which are compressed once at its end.

## What was tested

- **Very long answers** (HMMT, up to 81,920 tokens, 4B and 9B): the default scores 1.6 ± 3.1 points above dense,
  rank 16 everywhere 2.4 ± 3.5 below. **With `-w8` it loses 5.3 ± 3.3 points**: do not use that for long reasoning.
- **Code** (LiveCodeBench, 131 problems, 9B): the default and dense each solve 170 of 262 in two runs.
- **Smaller is worse from some point on**: an average rank of 8 loses 10 points on HMMT.
- A **fixed basis** computed once, as in SPARE, does not work well on this model: 73.6% on GSM8K at rank 16.

[docs/results.md](docs/results.md) has every experiment, the comparison with other methods, and how to repeat it.

## Limits

- No prefix caching of recurrent states (the launcher passes `--disable-radix-cache`) and no speculative decoding.
- Every request still has a dense state while its prompt is processed.
- Uneven ranks were tested on Qwen3.5-4B and 9B. Equal ranks also ran on 27B and 35B-A3B, with a simpler rule (`rotate`).
- Tested on math, code and long chats, in English. Long documents and other languages are untested.
- The batch scripts in `slurm/` are written for our cluster: change the log folder, the partition and `slurm/env.sh` for
  yours.

## Related work

The core idea is not new. [ReBasis](https://arxiv.org/abs/2612.27979) also keeps a low-rank state per request and updates
it at every token; its authors have released no code that we know of. New here are, as far as we know, the repair that
makes its rule work in bf16 and choosing uneven ranks by their effect on the model's output. Also compared:
[SPARE](https://arxiv.org/abs/2611.07552) (one fixed basis), [SinkState](https://arxiv.org/abs/2611.14246),
[FastRebase](https://arxiv.org/abs/2612.28739) (both rebuilt from their papers) and
[LeapQuant](https://arxiv.org/abs/2609.38166) (its authors' kernels).

## License

[MIT](LICENSE). SGLang and LeapQuant are installed separately and keep their own license, Apache-2.0.
