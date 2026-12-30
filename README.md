# low-rank-qwen

**Faster decoding with much smaller states for Qwen3.5, Qwen4, GLM-5.3-Flash and Kimi**, as a drop-in
[SGLang](https://github.com/sgl-project/sglang) server.

| | tokens per second, against SGLang as shipped | state memory per chat |
|---|---|---|
| Qwen3.5-4B, one H200, 256 chats | **1.8x** | 48 → 5 MiB, **9.6x smaller** |
| Qwen4-35B-A3B, one H200, 512 chats | **1.56x** | 60 → 6.2 MiB, **9.7x smaller** |
| GLM-5.3-Flash, four H200, 512 chats | **1.2x** | 136 → 19 MiB, **7.2x smaller** |

No measurable loss of right answers on hard math problems (HMMT). With only a few chats the speed is about the same.
[All tests and limits](docs/details.md#what-was-tested)

## Quick start

You need Linux, an NVIDIA H100 or H200 with a driver for CUDA 13, `gcc`, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Teddygat0r/low-rank-qwen && cd low-rank-qwen
uv sync
uv run python -m lowrank_qwen.serve --model-path Qwen/Qwen3.5-4B --port 30000
```

After a few minutes (10 to 15 for GLM) the log says `The server is fired up and ready to roll!` Then ask it something. It speaks the OpenAI API:

```bash
curl http://localhost:30000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen/Qwen3.5-4B",
  "messages": [{"role": "user", "content": "What is 17 * 23?"}]
}'
```

## Models

**Ready to serve:** Qwen3.5-4B, 9B and 27B, Qwen4-35B-A3B, and GLM-5.3-Flash.

```bash
uv run python -m lowrank_qwen.serve --model-path Qwen/Qwen3.5-27B
uv run python -m lowrank_qwen.serve --model-path Qwen/Qwen4-35B-A3B
uv run python -m lowrank_qwen.serve --model-path zai-org/GLM-5.3-Flash --tp-size 4 --state adaptive-u16-int8-w8-r16
```

**Kimi K3, Kimi Linear, another Qwen3.5, or your own fine-tune:** measure once on one GPU, then serve.

```bash
uv run python -m lowrank_qwen.calibrate --model-path my-org/my-qwen3.5 --out ranks.pt
uv run python -m lowrank_qwen.serve     --model-path my-org/my-qwen3.5 --ranks ranks.pt
```

This takes minutes for Qwen3.5 and hours for Kimi K3, which has only been tested on its first layers. Kimi also needs `--trust-remote-code` in both
commands. [More](docs/details.md#your-own-model)

All other SGLang options work as usual, except reuse of shared prompt beginnings (prefix caching).

## How it works

These models keep a fixed-size memory per chat, the *recurrent state*, and read and write all of it for every token. We store each state as two
thin matrices (a *low-rank* form), with more room for the states that matter most to the output. New tokens wait in a small buffer and are
merged in every 8 tokens. [The idea step by step, with figures](docs/writeup.md)

## More

- [Details](docs/details.md): state formats, other GPUs, options, tests, limits
- [Every experiment](docs/results.md), and [Kimi and GLM](docs/kimi-linear.md)
- We started from our own idea of low-rank states per chat, and later also built on [ReBasis](https://arxiv.org/abs/2612.27979) and
  [LeapQuant](https://arxiv.org/abs/2609.38166): [what is ours and what is theirs](docs/details.md#related-work)

[MIT license](LICENSE). SGLang is installed separately and keeps its own license, Apache-2.0.
