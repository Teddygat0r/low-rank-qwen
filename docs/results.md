# Results

All on H200 GPUs with SGLang 1.0.1. *SGLang* means as shipped, with uncompressed 32-bit states. Speeds are tokens per second of all chats together, with prompts
of 128 tokens. ± is a 95% interval for HMMT differences.

## Speed

**Qwen3.5-4B, one GPU**

| | state per chat | 1 chat | 32 chats | 256 chats |
|---|---:|---:|---:|---:|
| SGLang | 48 MiB | 320 | 7,205 | 19,550 |
| SGLang, 16-bit states, FlashInfer kernel | 24 MiB | 326 | 8,059 | 25,746 |
| [LeapQuant](https://arxiv.org/abs/2609.38166), 8-bit states | 20 MiB | 301 | 8,105 | 29,393 |
| **ours** | **5.0 MiB** | 324 | **9,064** | **36,028** (1.84x) |

**Qwen4-35B-A3B, one GPU**

| | state per chat | 32 chats | 256 chats | 512 chats |
|---|---:|---:|---:|---:|
| SGLang | 60 MiB | 2,602 | 8,826 | 11,984 |
| SGLang, 16-bit states, FlashInfer kernel | 30 MiB | 2,767 | 10,365 | 14,866 |
| **ours** | **6.2 MiB** | **2,881** | **12,097** | **18,686** (1.56x) |

**GLM-5.3-Flash**, official 8-bit weights, 136 MiB of states per chat with SGLang and **19 MiB** with ours in 8 bits

| | chats | SGLang | LeapQuant | ours | ours against SGLang |
|---|---:|---:|---:|---:|---:|
| four GPUs | 512 | 11,590 | 13,327 | 14,110 | 1.22x |
| | 1,024 | 15,172 | 18,584 | 20,101 | 1.32x |
| | 2,048 | does not fit | not run | 25,534 | |
| eight GPUs, `--attn-dp-size 8` | 512 | 18,777 | 20,483 | 21,887 | 1.17x |
| | 1,024 | 26,154 | 30,028 | 32,733 | 1.25x |
| | 2,048 | 32,112 | 39,599 | 42,953 | 1.34x |
| | 3,072 | 37,182 | not run | 52,974 | 1.42x |

Against LeapQuant (its authors' kernels in our server, `leapquant-kda`) ours is 6 to 9% faster here. On eight GPUs a small part of that probably comes from
our GPUs writing their states back at the same step, which this LeapQuant setup does not do.

Why GLM gains less than Qwen: most of its time goes to the experts, which we do not touch. With 512 chats on four GPUs the states take 21% of a step in SGLang and 4%
in ours.

## Accuracy

**HMMT**: competition math with answers of up to 81,920 tokens. Right answers, one number per run:

| | of | SGLang | ours | SGLang with 16-bit states |
|---|---:|---:|---:|---:|
| Qwen3.5-4B | 132 | 84, 84 | 84, 78, 82, 81 | **65, 64** |
| Qwen3.5-9B | 132 | 93, 91 | 94, 92 | **73, 72** |
| Qwen3.5-27B | 132 | 112, 111 | 109, 108 | |
| Qwen4-35B-A3B | 132 | 118, 109 | 109, 110 | |
| GLM-5.3-Flash, ours in 8 bits | 132 | 108, 107 | 109, 109 | |
| GLM-5.3-Flash, ours in 16 bits | 132 | 108, 107 | 111, 112 | |

- **No loss that we can measure.** Over the 4B, 9B, 27B and Qwen4 together, ours is 1.7 ± 2.9 points lower. A loss of a few points cannot be ruled out.
- **On the 4B, about 4 points more answers are unfinished** at the limit. We see no such difference on the 9B.
- **Careful with SGLang's own 16-bit states.** They look fine on short tests, but lose about 15 points here on the 4B and 9B.
- **Short math** (GSM8K, 1,000 problems, 4B): 919 to 933 right, SGLang 919 to 922. **Code** (LiveCodeBench, 131 problems, 9B): 88 and 83, SGLang 82 to 90.
- **Long prompts** (RULER, 4B, 32,000 and 64,000 tokens): level at 99 to 100%, but this test is easy.
- **Kimi Linear**: 920 of 1,000 on GSM8K, SGLang 916. **Kimi K3**: no benchmark, only its first 5 layers, where predictions barely move.

## Related work

**What is ours.** We came to low-rank states per chat, updated at every token, on our own, and had them running before we knew
[ReBasis](https://arxiv.org/abs/2612.27979) (December 2026), which published the same core idea before us. Also our own: merging 8 tokens at once, and the CUDA
kernels. New, as far as we know: giving every state its own rank by its effect on the output, and a repair that makes the rule of ReBasis work in 16 bits.

**What we took from others.** The formats that cut at every token (`adaptive-u16-bf16`, `adaptive-r16-bf16`) use the rule of ReBasis for which direction to drop, rebuilt from the paper. The
default does not. The 8-bit form of the full-size states of GLM and Kimi follows [LeapQuant](https://arxiv.org/abs/2609.38166), with our own code and rounding.

**Also compared:** [SPARE](https://arxiv.org/abs/2611.07552), [SinkState](https://arxiv.org/abs/2611.14246) and [FastRebase](https://arxiv.org/abs/2612.28739).

## Full lab notes

Every experiment, with job numbers, failed ideas and how to repeat it: [notes of December 2026](https://github.com/Teddygat0r/low-rank-qwen/tree/685f7a8b6482b1f597f5b717ecd6345218cafcda/docs).
