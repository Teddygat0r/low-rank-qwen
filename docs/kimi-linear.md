# Low-rank states for Kimi Linear

Kimi Linear (`moonshotai/Kimi-Linear-48B-A3B-Instruct`) keeps one recurrent state of 128 x 128 numbers for each of 32
heads in 20 of its 27 layers. This is Kimi Delta Attention, KDA (arXiv 2510.26692). It is Qwen3.5's Gated DeltaNet with one
change: every key coordinate forgets at a speed of its own, not only every head. This page asks whether our low-rank states
work here too.

Work in progress. Every number names its job.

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

Dense server, SGLang 1.0.1 with its own CUDA kernel for KDA, states in float32 (job 25604):

| requests | tokens/s | one step | of it states |
|---|---|---|---|
| 32 | 2,444 | 13.1 ms | 0.91 ms (7%) |
| 128 | 5,534 | 23.1 ms | not measured |
| 256 | 8,239 | 31.1 ms | 6.42 ms (21%) |

Two thirds of a step is the mixture of experts (20.5 ms at 256 requests). **So even free states would make this server only 1.26x
faster at 256 requests, and 1.07x at 32.** In Qwen3.5-4B the states are about half of a step at 256 requests (6.9 ms of an
estimated 13.4 ms, from the tables in the README). SGLang also warns that it has no tuned settings for this model's experts;
faster experts would raise the share of the states.

Estimate for our format, average rank 16 in bf16, written back every 8 tokens:

| per request | dense, float32 | dense, bf16 | ours |
|---|---|---|---|
| memory | 40 MiB | 20 MiB | 8.1 MiB (7.5 for the rows, 0.6 for the decays per channel) |
| read and written per token | 80 MiB | 40 MiB | about 7.5 MiB |

Qwen3.5-4B has 768 such states and needs 0.8 ms per step for them with our CUDA kernels. Kimi Linear has 640, and the decays
add about 1.3 KiB to the 10 KiB that a state moves per token. So I expect 0.7 to 0.9 ms instead of 6.4 ms, and **a server that is about
1.2x faster at 256 requests, 1.14x at 128 and 1.05x at 32**. The sure gain is memory: 5x less per request, 8 GiB less at 256 requests.
