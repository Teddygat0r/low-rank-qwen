# Guide

The [front page](../README.md) gets a server running. This page helps you tune it, use another model, and know the limits.

## Options

Every option that `lowrank_qwen.serve` does not know goes to SGLang.

| You want | Add |
|---|---|
| more than 512 chats at once | `--max-running-requests N --cuda-graph-max-bs-decode N` (without the second, speed drops by more than half) |
| more speed for Qwen3.5 with 128 chats or more, or with long prompts | `--decode-attention-backend flashinfer` |
| GLM on eight GPUs | `--tp-size 8 --attn-dp-size 8`: every GPU does the attention for its own chats. Better from about 1,000 chats on |
| to fix "out of memory" at startup with 2,000 chats or more on GLM | `--context-length 32768`, or whatever your longest chat needs |

At the top of the log, `State format: adaptive-...` says that our states are in use. `uv run pytest` checks the installation.

## State formats

The launcher picks a good format. `--state` changes it:

| `--state` | Use it for | GPU |
|---|---|---|
| `adaptive-u16-int8-w8-r16` | 8-bit, the smallest. Default for Qwen; for GLM and Kimi add it yourself | H100, H200 |
| `adaptive-u16-bf16-w8-r16` | 16-bit. Default for GLM and Kimi: 1.5 times the size, equally fast | H100, H200 |
| `adaptive-u16-bf16` | Qwen3.5 on other GPUs; slower | any, tested on H200 |
| `adaptive-r16-bf16` | Qwen3.5 without measured ranks; slightly less accurate | any, tested on H200 |

## Models

| Model | Ready to serve | Good to know |
|---|---|---|
| Qwen3.5-4B, 9B, 27B | yes | |
| Qwen4-35B-A3B | yes | text only. Images need `--trust-remote-code`, which we have not tested |
| GLM-5.3-Flash | yes | needs four H200. The first start takes about ten minutes longer |
| Kimi Linear | measure first | needs `--trust-remote-code` |
| Kimi K3 | measure first | needs `--trust-remote-code` and many GPUs. **Only its first 5 layers were tested** |
| other dense Qwen3.5, fine-tunes | measure first | |

### Measuring a model

Our states get more room where the model needs it. For a new model, measure once where that is:

```bash
uv run python -m lowrank_qwen.calibrate --model-path my-org/my-model --out ranks.pt
uv run python -m lowrank_qwen.serve     --model-path my-org/my-model --ranks ranks.pt
```

- **Time on one H200:** 4 to 12 minutes for Qwen3.5, about 2 hours for GLM, about 5 for Kimi K3 (extrapolated). One GPU is enough even for K3, as it is read
  from disk layer by layer, but it takes 170 GiB of main memory (GLM: 150).
- **Try a large model on a few layers first** with `--layers 5`. `--check` then prints how far the model's predictions move (Kimi and GLM only).
- **Your own texts:** `--texts my-texts.jsonl`, one `{"text": ...}` per line. Use texts like those the model will serve.
- Mixture-of-experts versions of Qwen3.5 are not supported.
- Test the result on long answers before you rely on it. Short tests miss problems.

## Guessing ahead (MTP)

Experimental, off by default, for Qwen3.5. The model guesses three tokens and checks them in one step. That makes the 4B about twice as fast with up to 32
chats, but slower with 256. On hard math (HMMT) the 4B solves as many problems as without it; other sizes were not tested in this setup.

```bash
uv run python -m lowrank_qwen.serve --model-path Qwen/Qwen3.5-4B --speculative-algorithm NEXTN --speculative-eagle-topk 1 \
    --speculative-num-steps 3 --speculative-num-draft-tokens 4 --max-running-requests 256 --mem-fraction-static 0.65
```

## Limits

- **No prefix caching**: prompts with the same beginning are each read in full.
- **Few chats or long prompts gain little.** With 8 chats the speed is about the same, and with prompts of 16,000 tokens the lead is 6 to 7%.
- **A small loss of accuracy is possible.** We measure none, but a few points could hide in the noise ([results](results.md#accuracy)).
- **Copying long text word for word is a weak spot**: where the original is sure of the next token, ours picks another one 11 to 18 times in 1,000.
- Tested on math, code and long chats in English. Other languages were not tested.
