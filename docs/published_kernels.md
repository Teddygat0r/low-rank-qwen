# Published kernels for Gated DeltaNet states

Kernels for one decode step of a Gated DeltaNet layer (or a close relative) that were public on 2026-12-25, with links.
The comparison itself is in [results.md](results.md#the-published-kernels-one-by-one). Kernels that make several tokens
per step (speculative decoding) are out of scope; the last section only names them.

- **Format**: how a state is stored, and MiB per request for the 24 layers of Qwen3.5-4B.
- **Writes**: "every token", or "every 16" for kernels that collect tokens in a buffer first.
- **Claimed**: the authors' own number, on their GPU and often on other shapes. Do not compare claims with each other.
- **Here**: our measurement on one H200, milliseconds per token for 24 layers at 32 and at 256 requests.

## Run here

`scripts/fetch_kernels.sh` downloads them and `scripts/race_kernels.py` calls them.

| kernel | licence | format | writes | claimed | here, 32 / 256 |
|---|---|---|---|---|---|
| [SGLang](https://github.com/sgl-project/sglang) 1.0.1, Triton kernel, from [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (FLA) | Apache-2.0 | fp32 48, bf16 24 | every token | – | fp32 0.943 / 6.93, bf16 0.543 / 3.81 |
| [sglang#47137](https://github.com/sgl-project/sglang/pull/47137) (open): narrower tile of the same kernel | Apache-2.0 | fp32 48 | every token | – | 0.877 / 7.23 |
| SGLang's CuTe DSL kernel ([sglang#52095](https://github.com/sgl-project/sglang/pull/52095)); its bf16 mode refuses to run on an H200 | Apache-2.0 | fp32 48 | every token | – | 1.25 / 7.44 |
| SGLang's buffered kernel (ReplaySSM) | Apache-2.0 | fp32 52.5, bf16 28.5 | every 16 | – | fp32 0.701 / 3.96, bf16 0.496 / 2.99 |
| [sglang#54894](https://github.com/sgl-project/sglang/pull/54894) (open): int8, a scale per row | Apache-2.0 | int8 12.4 | every token | +10.3% over FlashInfer bf16 (4B, batch 64) | 0.559 / 3.95 |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) 0.7.7, `gated_delta_rule_decode_pretranspose`. [sglang#55288](https://github.com/sgl-project/sglang/pull/55288), [vllm#41966](https://github.com/vllm-project/vllm/pull/41966) and [TensorRT-LLM#13645](https://github.com/NVIDIA/TensorRT-LLM/pull/13645) call this kernel | Apache-2.0 | fp32 48, bf16 24 | every token | 80 µs per layer at batch 128 on an H200 (sglang#55288); +3.2% for a whole 397B server (vllm#41966) | fp32 0.862 / 6.69, bf16 0.501 / 3.54 |
| FlashInfer, states stored by key (`gated_delta_rule_decode`) | Apache-2.0 | fp32 48 | every token | – | 0.996 / 7.51 |
| [vLLM](https://github.com/vllm-project/vllm) 0.35.0, Triton kernel, tuned in [vllm#63864](https://github.com/vllm-project/vllm/pull/63864) | Apache-2.0 | fp32 48, bf16 24 | every token | 1.02x to 1.11x over FLA from batch 32 on, H200 | fp32 0.855 / 6.64, bf16 0.542 / 3.63 |
| vLLM 0.35.0, compiled CUDA kernel (also does the norm and gate behind it) | Apache-2.0 | fp32 48, bf16 24 | every token | – | fp32 0.944 / 6.86, bf16 0.524 / 3.63 |
| The same on vLLM's main branch, with prefetching ([vllm#72290](https://github.com/vllm-project/vllm/pull/72290) and later commits) | Apache-2.0 | bf16 24 | every token | – | 0.516 / 3.48 |
| [vllm#73541](https://github.com/vllm-project/vllm/pull/73541) (open): one group of threads per head, plain CUDA | Apache-2.0 | bf16 24 | every token | 1.77 TB/s on an H100 | 1.09 / 6.74 |
| vLLM 0.35.0, ReplaySSM ([vllm#62004](https://github.com/vllm-project/vllm/pull/62004)). The [authors' repository](https://github.com/Johnny-Liou/ReplaySSM) ([arXiv 2610.13778](https://arxiv.org/abs/2610.13778)) has the same kernel | Apache-2.0 | fp32 52.5, bf16 28.5 | every 16 | 1.46x to 1.80x over the dense kernel at batch 256 | fp32 0.727 / 3.95, bf16 0.518 / 3.03 |
| vLLM main, ReplaySSM: reads state and buffer apart | Apache-2.0 | fp32 52.5, bf16 28.5 | every 16 | – | fp32 0.802 / 4.70, bf16 0.587 / 3.37 |
| ReplaySSM authors' `low_precision/gdn/fp8_nonflush.py` | Apache-2.0 | fp8 for reading plus an fp16 copy, 44 | every 16; writing needs Blackwell, so only reading is timed | – (B300) | 0.251 / 1.34 without writing |
| [vllm#75885](https://github.com/vllm-project/vllm/pull/75885) (open): int8 in memory, unpacked to fp32 for every token | Apache-2.0 | int8 12.4 | every token | saves memory, no speed claimed | 5.15 / 37.99 |
| [LeapQuant](https://github.com/leapquant/LeapQuant) ([arXiv 2609.38166](https://arxiv.org/abs/2609.38166), [NVlabs/kda#10](https://github.com/NVlabs/kda/pull/10)), TileLang | Apache-2.0 | int8, 4 extra rows and a buffer, 20.3 | every 16 | – | 0.455 / 2.09 |
| [STEPQuant](https://github.com/Dreamer-Toby/STEPQuant) ([arXiv 2609.38169](https://arxiv.org/abs/2609.38169)) | none given | 4 to 16 bits by head, 9.4 | every token, by a second stream | 2.91x over fp32 at batch 512, +20.5% for a whole model, A800 | 2.65 / 10.03 |
| [zz774ever/fp8-replayssm-gdn-kernel](https://github.com/zz774ever/fp8-replayssm-gdn-kernel) | MIT | fp8 and a buffer, 16.6 | every 16 | 1.61x to 1.73x at batch 64, RTX 4090 | 0.615 / 3.09 |
| [Noman654/hybrid-llm-serving](https://github.com/Noman654/hybrid-llm-serving), `kernels/replay` | Apache-2.0 | bf16 28.5 | every 16, in a kernel of its own | 1.72x for a whole serving mix with four other changes, H100 | 0.641 / 2.85 |
| [kingsleykimm/h100_gdn_cuda](https://github.com/kingsleykimm/h100_gdn_cuda) | MIT | bf16 24, and a second copy to write to | every token | – | 2.12 / 16.37 |
| [TokenSpeed](https://github.com/lightseekorg/tokenspeed), Triton kernel | MIT | fp32 48, bf16 24 | every token | – | fp32 1.26 / 7.31, bf16 0.902 / 5.89 |
| [Baladhurgesh/kernel-forge](https://github.com/Baladhurgesh/kernel-forge), also [on Hugging Face](https://huggingface.co/baladhurgesh97/triton-gdn-decode) | MIT | fp32 48, bf16 24 | every token | +7% for a whole model, GB10 | fp32 1.06 / 6.74, bf16 0.598 / 3.54 |
| [danialhasan/inference-engineering](https://github.com/danialhasan/inference-engineering), `deltanet-triton-autoresearch` | none given | int8 13.5 | every token | – | 0.926 / 7.08 |
| [BranchingNLP/FlashGDN](https://github.com/BranchingNLP/FlashGDN), its recurrent kernel (meant for training) | MIT | fp32 48 | every token | – | 1.90 / 14.64 |

Entries of the MLSys 2026 kernel contest. All keep fp32 states (48 MiB) and write them every token; none states a licence
except maiaryan (MIT). Their claims are speed-ups over a PyTorch reference and say little here.

| entry | here, 32 / 256 |
|---|---|
| [romitjain/kachua-mlsys](https://github.com/romitjain/kachua-mlsys), the winner | 0.817 / 6.30 |
| [KarnbirKhera](https://github.com/KarnbirKhera/KarnbirKhera-MLSys2026-gdn_decode), CuTe DSL | 0.827 / 6.41 |
| [maiaryan/group08-gdn-kernels](https://github.com/maiaryan/group08-gdn-kernels), tuned by hand | 0.837 / 6.58 |
| [yahya010/gdn-decode-leaderboard](https://github.com/yahya010/gdn-decode-leaderboard) | 0.857 / 6.69 |
| [yahya010/gdn-decode-makora](https://github.com/yahya010/gdn-decode-makora) | 1.20 / 9.25 |
| [samanamp/gated-delta-network-kernel](https://github.com/samanamp/gated-delta-network-kernel), Triton | 0.881 / 7.45 |
| [ccs1112/gated-delta-net-kernels](https://github.com/ccs1112/gated-delta-net-kernels) ("correct, not fast") | 8.69 / 62.47 |
| [Weili-0234](https://github.com/Weili-0234/gdn-decode-kernel-cutile-mlsys-26-fib), cuTile | 7.01 / 52.57 |

Kimi Delta Attention (KDA) has one decay per key dimension instead of one per head, so these are only near relatives:

| kernel | licence | here, 32 / 256 |
|---|---|---|
| SGLang, Triton | Apache-2.0 | fp32 1.09 / 7.46, bf16 0.559 / 3.79 |
| [inclusionAI/cuLA](https://github.com/inclusionAI/cuLA), CuTe DSL | Apache-2.0 | fp32 0.977 / 7.39, bf16 0.730 / 5.04 |

### All numbers

Milliseconds per token for the 24 linear-attention layers of Qwen3.5-4B by requests at once, one H200, writing back included.
MiB per request count the buffers. **Error**: of the output against float64 after 64 to 96 tokens, for inputs with few
directions per head (only rounding is left) and for fully random ones (which no low rank can hold).

| kernel | MiB per request | 1 | 8 | 32 | 128 | 256 | 512 | error, few | error, any |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ReplaySSM authors, CuTe DSL, fp8, reading only | 44.0 | 0.113 | 0.142 | 0.251 | 0.732 | 1.34 | 2.71 | 1.95% | 2.14% |
| LeapQuant, int8 | 20.3 | 0.183 | 0.246 | 0.455 | 1.17 | 2.09 | 3.99 | 0.48% | 0.68% |
| hybrid-llm-serving, buffered, bf16 | 28.5 | 0.170 | 0.303 | 0.641 | 1.61 | 2.85 | 5.62 | 0.48% | 0.34% |
| SGLang, buffered, bf16 | 28.5 | 0.130 | 0.207 | 0.496 | 1.57 | 2.99 | 5.85 | 0.54% | 0.40% |
| vLLM, ReplaySSM, bf16 | 28.5 | 0.157 | 0.230 | 0.518 | 1.60 | 3.03 | 5.90 | 0.51% | 0.37% |
| zz774ever, buffered, fp8 | 16.6 | 0.215 | 0.355 | 0.615 | 1.65 | 3.09 | 6.05 | 2.85% | 2.93% |
| vLLM main, ReplaySSM, bf16 | 28.5 | 0.166 | 0.252 | 0.587 | 1.79 | 3.37 | 6.53 | 0.48% | 0.36% |
| vLLM main, compiled, bf16 | 24.0 | 0.124 | 0.197 | 0.516 | 1.80 | 3.48 | 6.91 | 0.89% | 0.67% |
| FlashInfer, bf16 | 24.0 | 0.056 | 0.163 | 0.501 | 1.82 | 3.54 | 6.97 | 0.73% | 0.76% |
| kernel-forge, bf16 | 24.0 | 0.151 | 0.253 | 0.598 | 1.85 | 3.54 | 7.05 | 0.75% | 0.77% |
| vLLM, compiled, bf16 | 24.0 | 0.113 | 0.199 | 0.524 | 1.86 | 3.63 | 7.26 | 0.89% | 0.67% |
| vLLM, Triton, bf16 | 24.0 | 0.080 | 0.171 | 0.542 | 1.87 | 3.63 | 7.16 | 0.73% | 0.76% |
| SGLang, Triton, bf16 | 24.0 | 0.081 | 0.171 | 0.543 | 1.96 | 3.81 | 7.42 | 0.75% | 0.77% |
| SGLang int8 (#54894) | 12.4 | 0.081 | 0.199 | 0.559 | 1.98 | 3.95 | 7.86 | 2.80% | 2.83% |
| vLLM, ReplaySSM, fp32 | 52.5 | 0.179 | 0.290 | 0.727 | 2.10 | 3.95 | 8.25 | 0.48% | 0.32% |
| SGLang, buffered, fp32 | 52.5 | 0.156 | 0.260 | 0.701 | 2.09 | 3.96 | 8.28 | 0.51% | 0.36% |
| vLLM main, ReplaySSM, fp32 | 52.5 | 0.220 | 0.317 | 0.802 | 2.47 | 4.70 | 9.29 | 0.44% | 0.31% |
| TokenSpeed, Triton, bf16 | 24.0 | 0.228 | 0.316 | 0.902 | 3.11 | 5.89 | 11.46 | 0.73% | 0.76% |
| contest: kachua (winner), fp32 | 48.0 | 0.069 | 0.244 | 0.817 | 3.12 | 6.30 | 12.63 | 0.45% | 0.29% |
| contest: KarnbirKhera, CuTe DSL, fp32 | 48.0 | 0.070 | 0.239 | 0.827 | 3.13 | 6.41 | 12.75 | 0.45% | 0.29% |
| contest: maiaryan, tuned, fp32 | 48.0 | 0.074 | 0.245 | 0.837 | 3.24 | 6.58 | 13.23 | 0.45% | 0.29% |
| vLLM, Triton, fp32 | 48.0 | 0.069 | 0.242 | 0.855 | 3.26 | 6.64 | 13.23 | 0.17% | 0.17% |
| contest: yahya010, leaderboard, fp32 | 48.0 | 0.074 | 0.246 | 0.857 | 3.25 | 6.69 | 13.26 | 0.45% | 0.29% |
| FlashInfer, fp32 | 48.0 | 0.087 | 0.263 | 0.862 | 3.22 | 6.69 | 13.16 | 0.17% | 0.17% |
| vLLM fused CUDA (#73541), bf16 | 24.0 | 0.264 | 0.528 | 1.09 | 3.54 | 6.74 | 13.07 | 0.73% | 0.76% |
| kernel-forge, fp32 | 48.0 | 0.266 | 0.393 | 1.06 | 3.49 | 6.74 | 13.40 | 0.25% | 0.23% |
| vLLM, compiled, fp32 | 48.0 | 0.133 | 0.295 | 0.944 | 3.48 | 6.86 | 13.62 | 0.23% | 0.23% |
| SGLang, Triton, fp32 | 48.0 | 0.122 | 0.267 | 0.943 | 3.52 | 6.93 | 13.76 | 0.25% | 0.23% |
| deltanet-triton-autoresearch, int8 | 13.5 | 0.129 | 0.334 | 0.926 | 3.42 | 7.08 | 14.16 | 2.30% | 2.35% |
| SGLang, narrow tile (#47137), fp32 | 48.0 | 0.072 | 0.248 | 0.877 | 3.45 | 7.23 | 15.29 | 0.25% | 0.23% |
| TokenSpeed, Triton, fp32 | 48.0 | 0.249 | 0.418 | 1.26 | 3.88 | 7.31 | 14.24 | 0.17% | 0.17% |
| SGLang, CuTe DSL, fp32 | 48.0 | 0.132 | 0.481 | 1.25 | 3.81 | 7.44 | 14.54 | 0.17% | 0.17% |
| contest: samanamp, Triton, fp32 | 48.0 | 0.073 | 0.249 | 0.881 | 3.46 | 7.45 | 15.06 | 0.45% | 0.29% |
| FlashInfer, key-major, fp32 | 48.0 | 0.094 | 0.307 | 0.996 | 3.64 | 7.51 | 14.80 | 0.17% | 0.17% |
| contest: yahya010, makora, fp32 | 48.0 | 0.086 | 0.336 | 1.20 | 4.62 | 9.25 | 18.53 | 0.45% | 0.29% |
| STEPQuant, 6 bits on average | 9.4 | 0.881 | 1.48 | 2.65 | 5.84 | 10.03 | 18.22 | 25.28% | 26.10% |
| FlashGDN, fp32 | 48.0 | 0.422 | 0.514 | 1.90 | 7.39 | 14.64 | 28.73 | 0.45% | 0.29% |
| h100_gdn_cuda, bf16 | 24.0 | 0.220 | 0.615 | 2.12 | 8.23 | 16.37 | 32.17 | 4.30% | 1.05% |
| vLLM int8 storage (#75885) | 12.4 | 0.370 | 1.54 | 5.15 | 19.23 | 37.99 | 75.40 | 2.81% | 2.83% |
| contest: Weili-0234, cuTile, fp32 | 48.0 | 0.634 | 2.05 | 7.01 | 26.41 | 52.57 | 104.23 | 0.45% | 0.29% |
| contest: ccs1112, fp32 | 48.0 | 1.73 | 2.33 | 8.69 | 31.82 | 62.47 | 123.74 | 0.45% | 0.29% |
| ours, average 12, int8 | 4.2 | 0.073 | 0.081 | 0.123 | 0.291 | 0.489 | 0.873 | 1.66% | 64.08% |
| ours, average 16, int8 | 5.0 | 0.068 | 0.078 | 0.124 | 0.305 | 0.526 | 0.959 | 1.76% | 60.12% |
| ours, average 12, bf16 | 7.5 | 0.068 | 0.084 | 0.144 | 0.382 | 0.656 | 1.20 | 0.54% | 63.98% |
| ours, average 16, bf16 | 9.0 | 0.064 | 0.088 | 0.158 | 0.427 | 0.760 | 1.42 | 0.53% | 60.05% |
| KDA: SGLang, Triton, bf16 | 24.0 | 0.083 | 0.173 | 0.559 | 1.95 | 3.79 | 7.56 | 0.68% | 0.71% |
| KDA: cuLA, CuTe DSL, bf16 | 24.0 | 0.106 | 0.282 | 0.730 | 2.81 | 5.04 | 9.69 | 0.68% | 0.71% |
| KDA: cuLA, CuTe DSL, fp32 | 48.0 | 0.136 | 0.353 | 0.977 | 4.14 | 7.39 | 14.11 | 0.17% | 0.17% |
| KDA: SGLang, Triton, fp32 | 48.0 | 0.081 | 0.416 | 1.09 | 3.90 | 7.46 | 14.64 | 0.17% | 0.17% |
| ours, average 16, bf16, earlier Triton kernels | 9.0 | 0.152 | 0.244 | 0.357 | 0.903 | 1.63 | 3.07 | as above | as above |
| ours, average 16, int8, earlier Triton kernels | 5.0 | 0.170 | 0.225 | 0.399 | 1.06 | 1.96 | 3.77 | as above | as above |

- Two rounds each: they agree within 2% up to 128 requests, and within 13% at 256 and 512 (mostly the fp32 kernels vary).
- Some kernels take prepared inputs (for example normalised keys, or the decay already computed), which the time leaves out; the
  results files name them. vLLM's compiled kernels do more than the others: also the norm and the gate behind the state.
- vllm#73541 moves its 24 MiB in and out at 1.9 TB/s here, near the 1.77 TB/s its author gives for an H100. SGLang's and
  FlashInfer's bf16 kernels reach 3.4 and 3.6 TB/s.
- STEPQuant: the bits per head are ours, as its published choice is for other models. By bits, its error is 29.9% (4), 7.6%
  (6), 2.0% (8) and 0.17% (16). We did not reproduce its speed-up over fp32, and do not know why.
- h100_gdn_cuda takes its decay in bf16, which probably explains the larger error with few directions.
- Jobs 25088 to 25091, 25115, 25125, 25137 and 25142 on 2026-12-25; ours at average 16 again on 2026-12-26 with faster kernels (25949).
  Average 12 was not measured again.

## Not run: cannot run on an H200

| what | format | the authors' numbers | why not |
|---|---|---|---|
| ReplaySSM authors' other `low_precision` kernels | fp16, fp8, nvfp4 | B300 | use tensor instructions of Blackwell (`tcgen05`) or its 4-bit conversions |
| Flash-GDN2, [arXiv 2612.14177](https://arxiv.org/abs/2612.14177) | fp8 | reads its states at 6,726 GB/s, Blackwell | Hopper is announced as "part 2"; also a different update rule |
| NVIDIA [cuDNN](https://docs.nvidia.com/cudnn/operations/LinearAttention/gdn_decode_flashinfer_backend), Gated DeltaNet operation | bf16, fp16 | – | Blackwell only |
| FlashInfer, the second implementation of its kernel (`backend="cake_gdn"`) | fp32, bf16 | – | tried; stops with "supports only SM100a/SM103a/SM107a" (Blackwell) |
| FlashInfer, `packed_kda_decode` | KDA | – | Blackwell only |
| [TensorRT-LLM#22295](https://github.com/NVIDIA/TensorRT-LLM/pull/22295), buffered with fixed results | fp16 | – | Blackwell only |
| [drakerfire98/drakeyr-sm120-gdn](https://github.com/drakerfire98/drakeyr-sm120-gdn) | – | – | RTX 50 cards |
| [smyao/mk-replayssm-flush-buffer](https://github.com/smyao/mk-replayssm-flush-buffer) | – | – | Ascend |
| [ROCm/ATOM#838](https://github.com/ROCm/ATOM/pull/838), [ROCm/aiter#10152](https://github.com/ROCm/aiter/pull/10152), [#9977](https://github.com/ROCm/aiter/pull/9977) | – | – | AMD |
| arXiv [2612.12960](https://arxiv.org/abs/2612.12960) | KDA | – | CPUs |

## Not run: no code found

| what | format | when it writes | the authors' numbers |
|---|---|---|---|
| **DeltaLog**, [arXiv 2608.15533](https://arxiv.org/abs/2608.15533), the closest to our design among the exact ones | fp32 states, bf16 keys and fp32 updates in a buffer | every 8 (KDA: 4) | **H200: 1.34x to 1.60x over FLA** and 1.26x to 1.42x over vLLM's dense kernel at batch 64 to 512; server 1.08x to 1.20x |
| DAMP, [arXiv 2608.27513](https://arxiv.org/abs/2608.27513) | 9.9 bits on average | – | up to 2.59x for the kernel |
| Shared value basis, [arXiv 2612.02307](https://arxiv.org/abs/2612.02307) | 9.5x smaller | – | – |
| ReBasis, SinkState, FastRebase | low rank | – | see [results.md](results.md#compared-with-sinkstate-fastrebase-and-leapquant), with our rebuilds |

DeltaLog gains less over FLA than SGLang's and vLLM's buffered fp32 kernels do here at 256 requests (1.75x and 1.76x), and
those work the same way. Ours gains 8.9x, but is not exact.

## Not run: other reasons

- Inside engines, without a kernel to call alone: [llama.cpp](https://github.com/ggml-org/llama.cpp) (pull requests
  [#34787](https://github.com/ggml-org/llama.cpp/pull/34787), [#35124](https://github.com/ggml-org/llama.cpp/pull/35124),
  [#22587](https://github.com/ggml-org/llama.cpp/pull/22587)),
  [Modular MAX](https://github.com/modular/modular/tree/main/max/kernels/src/state_space) (whole server measured in [results.md](results.md#other-engines-small-batches-and-long-prompts)),
  [tuan3w/qwen-warp](https://github.com/tuan3w/qwen-warp), [NInfer-X](https://github.com/markvizfofo/NInfer-X),
  [antelope](https://github.com/HaberstrohSystems/antelope), [flashinfer-gdn-rs](https://github.com/mixlayer/flashinfer-gdn-rs).
- The same kernel as a row above: TensorRT-LLM 1.3.0 and LMDeploy
  ([#4389](https://github.com/InternLM/lmdeploy/pull/4389), [#4757](https://github.com/InternLM/lmdeploy/pull/4757),
  [#5028](https://github.com/InternLM/lmdeploy/pull/5028)) use FLA's;
  [syhya's contest entry](https://github.com/syhya/mlsys26-flashinfer-solution-gated-delta-net) switches between
  FlashInfer's and a Triton one; [yahya010/flashinfer-gdn-submission](https://github.com/yahya010/flashinfer-gdn-submission).
- Training or quality only: [NVIDIA Model Optimizer](https://nvidia.github.io/Model-Optimizer/) (imitates fp8 and 4-bit
  states), [StateQAT](https://github.com/Kiriti96-Ray/stateqat) (needs training),
  [unsloth-zoo#1761](https://github.com/unslothai/unsloth-zoo/pull/1761),
  [sglang#56965](https://github.com/sgl-project/sglang/pull/56965) (rounding at random).
- Prefill only: [FlashKDA](https://github.com/MoonshotAI/FlashKDA),
  [gdn-sm90a-tirx-report](https://github.com/Aharrypotter/gdn-sm90a-tirx-report),
  [GDN-QSA-sm80](https://github.com/Leslie360/GDN-QSA-sm80), [vllm#74553](https://github.com/vllm-project/vllm/pull/74553).
- For other shapes or rules: [volta-kernels](https://github.com/onceamore/volta-kernels) (V100, joined with the convolution),
  [Varlen-Gated-DeltaNet](https://github.com/CBG6682/Varlen-Gated-DeltaNet) (the rule of GDN-2),
  [sparse-gdn-decode](https://github.com/srikara-V/sparse-gdn-decode) (sparse weights),
  [GDN_Kernel_Optimization](https://github.com/Vivek8749/GDN_Kernel_Optimization),
  [GDN-model](https://github.com/Bhupendra-glitch/GDN-model) and
  [qwen-shinka-engine](https://github.com/smorce/qwen-shinka-engine) (0.8B models, no licence).
- Never run on a GPU by its author: [qwen3.8-27b-cuda-kernel](https://github.com/xetlan/qwen3.8-27b-cuda-kernel). Only a text:
  [replayssm_demo](https://github.com/nhakanasi/replayssm_demo). Empty:
  [gdn-kernel-dive](https://github.com/loaringlyc/gdn-kernel-dive). An archive:
  [gdn-opt-archive](https://github.com/wacodespace/gdn-opt-archive).
- Changes around the kernel, not in it: [vllm#75048](https://github.com/vllm-project/vllm/pull/75048),
  [vllm#77383](https://github.com/vllm-project/vllm/pull/77383), [vllm#62961](https://github.com/vllm-project/vllm/pull/62961),
  [sglang#52880](https://github.com/sgl-project/sglang/pull/52880) (buffer by row of the batch),
  [sglang#55896](https://github.com/sgl-project/sglang/pull/55896) (int8 in host memory).
- Found by search and not looked into: [cute-triadic-gdn](https://github.com/OliverSieberling/cute-triadic-gdn),
  [axiom](https://github.com/yhinai/axiom) (B200), [KuangjuX/gated-delta-network](https://github.com/KuangjuX/gated-delta-network),
  [fast-gated-delta-network](https://github.com/yatish04/fast-gated-delta-network),
  [GDN_18646](https://github.com/diacccc/GDN_18646),
  [ggml-gated-delta-net](https://huggingface.co/marcsun13/ggml-gated-delta-net),
  TensorRT-LLM [#24672](https://github.com/NVIDIA/TensorRT-LLM/pull/24672), and FlashInfer
  [#9706](https://github.com/flashinfer-ai/flashinfer/pull/9706), [#11261](https://github.com/flashinfer-ai/flashinfer/pull/11261),
  [#10259](https://github.com/flashinfer-ai/flashinfer/pull/10259), [#10035](https://github.com/flashinfer-ai/flashinfer/pull/10035),
  [#10357](https://github.com/flashinfer-ai/flashinfer/pull/10357).
- Avoid `Thibault7410/cuLA`: a copy of inclusionAI/cuLA that looked like malware to us. We did not run it.

Background: [vLLM on Qwen3.5 at 25k tokens/s](https://vllm.ai/blog/2026-08-06-qwen35-25k-tps),
[NVIDIA on ReplaySSM](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/),
arXiv [2607.16831](https://arxiv.org/abs/2607.16831) (B200 report), [2607.17979](https://arxiv.org/abs/2607.17979) (kernels
written by models), [2610.15139](https://arxiv.org/abs/2610.15139), [2602.04852](https://arxiv.org/abs/2602.04852).

## Several tokens per step (out of scope)

vLLM's and SGLang's kernels for checking guesses, among them [vllm#69419](https://github.com/vllm-project/vllm/pull/69419)
(FlashInfer's buffered kernel for Hopper, which takes 4 or 8 tokens), [vllm#76903](https://github.com/vllm-project/vllm/pull/76903),
[sglang#58753](https://github.com/sgl-project/sglang/pull/58753), [#51181](https://github.com/sgl-project/sglang/pull/51181),
[#58350](https://github.com/sgl-project/sglang/pull/58350), [#60074](https://github.com/sgl-project/sglang/pull/60074);
[mrtozner/sglang-sm89](https://github.com/mrtozner/sglang-sm89);
SpecLA, [arXiv 2607.16673](https://arxiv.org/abs/2607.16673).
