# Guessing tokens ahead with compressed states: a design

Speculative decoding means: guess a few tokens cheaply, let the model check all guesses in one pass, keep the ones it
agrees with. Qwen3.5 ships a small extra head for guessing (MTP). With 3 guesses a check covers 4 tokens per request and
keeps about 3.5 of them. This page asks how our low-rank states can work with it. A first version runs in the server,
with fp32 states and an untuned kernel: see the next section. The rest is the design study from before it. It measured
SGLang's MTP inside the server, and a prototype of a fast int8 kernel on its own.

**Short answer.** They fit together well. Wrong guesses are undone by forgetting rows of the buffer, which needs no copy
and no extra memory. The prototype checks 4 tokens at 256 requests in 1.23 ms, write-back included; SGLang needs 12.85
ms. Expected from 32 requests on with prompts up to 4k tokens: 1.3x to 1.5x the speed of dense MTP as SGLang ships it,
and 1.2x to 1.3x of its fastest setting. Against ours alone: 1.1x (256 requests, short prompts) to 2.5x (few requests or
long prompts).

## The first version in the server

`adaptive-u16-rebasis-w8-mtp3`: average rank 16 with sizes 4, 8 and full, fp32, 3 guesses, buffers written back after
every second check. It was built to be right, not fast. Qwen3.5-4B, one H200, at most 256 requests at once.

**The head guesses as well with our states as with dense ones.** Tokens kept per check, greedy, same prompts:

| | ours | dense fp32 |
|---|---:|---:|
| GSM8K, 1000 answers of about 350 tokens, two runs | 3.488, 3.481 | 3.474, 3.473 |
| AIME with reasoning, 64 answers of 4096 tokens | 3.501 | 3.487 |
| 16 prompts of 16,384 tokens, 1000 new tokens | 3.464 | 3.469 |

**Guessing changes our answers no more than running the server a second time does.** Greedy answers go apart at some
point, since numbers are rounded differently in another batch, and one other token changes the rest:

| | GSM8K, identical answers | GSM8K, tokens until the first difference | AIME | 16k prompts |
|---|---:|---:|---:|---:|
| ours: with against without guessing, two pairs | 310, 296 of 1000 | 240, 233 | 227, 201 | 213, 222 |
| ours without guessing: second run against first | 337 | 263 | 185 | 204 |
| dense: with against without guessing, two pairs | 544, 529 | 498, 476 | 446, 446 | 305, 305 |
| dense without guessing: second run against first | 1000 | none | none | none |

Two runs of ours without guessing differ because the write-backs of all requests share one clock, which stands somewhere
else when the second run begins, and what a write-back drops depends on where the tokens are in the buffer. With
guessing the clock starts again with every new batch, and there the second run gave the same 64 AIME answers and the
same 16 answers to long prompts, token by token.

**GSM8K, 1000 problems, solved in two runs each:** dense 922 and 922, dense with guessing 921 and 919, ours 919 and 916,
ours with guessing 914 and 915. Paired by problem, average of both runs: guessing changes ours by -0.3 ± 0.9 points and
dense by -0.2 ± 0.9. Ours against dense: -0.5 ± 1.1 without and -0.6 ± 1.2 with guessing. So no loss is visible, and one
of up to about a point could hide. HMMT and LiveCodeBench were not run. After one more safety check was added to the
code, a third run of ours with guessing solved 919, and gave the same AIME and 16k answers as before, token by token
(job 25365).

**Speed of this untuned version**, AIME prompts of 1024 tokens, tokens per second, all with fp32 states:

| requests | dense | dense + MTP | ours | ours + MTP |
|---|---:|---:|---:|---:|
| 32 | 6848 | 12891 | 7842 | 13758 |
| 256 | 16969 | 19434 | 24063 | 24927 |

Milliseconds per check:

| requests | | whole check | state: check | state: write-back or undo | copies | nothing runs |
|---|---|---:|---:|---:|---:|---:|
| 32 | dense + MTP | 8.87 | 1.76 | 0.93 | 0.14 | 0.26 |
| | ours + MTP | 8.72 | 1.28 | 0.46 | 0.32 | 0.62 |
| 256 | dense + MTP | 46.24 | 15.28 | 7.71 | 0.75 | 0.40 |
| | ours + MTP | 36.17 | 8.45 | 3.60 | 1.39 | 0.45 |

- **The GPU does wait at 32 requests**, 0.36 ms per check longer than with dense states. Nearly all of it is one gap per
  check (0.33 ms, against 0.04), after a copy and before a lookup by index. I take it that the CPU falls behind while it
  starts our write-back in many small steps; I did not trace it. At 256 requests there is no such gap.
- The Triton kernel takes 8.45 ms at 256 requests. The int8 prototype below takes 0.77 ms.
- The extra copies are ours: SGLang hands out queries, keys and values as strided views, and our kernel wants them
  packed.

**The kernel alone** (`tests/test_guessing.py`): 40 checks with random numbers of accepted tokens, ranks 4, 8, 16 and
full together. Requests sit out checks (138 times) and write-backs (81), end (62), and are thrown out and start again
(20). Largest difference of the outputs in fp32:

| | guessing to one token at a time | control: last bit of the inputs changed | control: tokens in other rows | guessing to float64 |
|---|---:|---:|---:|---:|
| keys from 3 directions, a cut loses nothing | 1.5e-6 | 1.4e-6 | 2.3e-6 | 1.3e-6 |
| random keys, before the first cut | 3.0e-7 | 2.2e-7 | 0 | |
| random keys, over all | 1.6e-4 | 5.4e-4 | 0.25 | 0.65, as one at a time |

So the kernel is right to the last bits, and the cuts make such differences grow.

Jobs: 25340, 25341, 25346, 25347 (answers and first profile), 25357 to 25360 (speed and profile), 25352 and 25354
(kernel test). Command: `AGAIN=1 MEM_FRACTION=0.65 sbatch ... slurm/same_answers.sbatch adaptive-u16-rebasis-w8-mtp3
gsm8k:1000 aime:64x4096 long:16x1000`, then `python scripts/same_answers.py compare LABEL LABEL`. For speed and profile,
no texts but `PROFILE="32x1024 256x1024" SPEED="32 256"`.

### How it hangs on SGLang

`sglang_adaptive/guessing.py` holds the kernel and `GuessingStore`. `sglang_states.py` connects it. No SGLang file is
edited; these functions are replaced when our plug-in loads (paths inside `sglang/srt/`, version 1.0.1):

| function | where | what ours does | for guessing |
|---|---|---|---|
| `_reconstruct_ssm_from_tuples` | `layers/attention/hybrid_linear_attn_backend.py:1540` | instead of redoing the accepted tokens, moves the fill level on | **new** |
| `ModelRunner._forward_raw` | `model_executor/model_runner.py:2383` | calls the store before and after each pass; before a check, writes back if a buffer may get too full | extended |
| `GDNAttnBackend.__init__` | `layers/attention/linear/gdn_backend.py:735` | makes the store; does nothing for the head that guesses, which shares the pool | extended |
| `GDNAttnBackend.forward_extend` | `gdn_backend.py:1552` | says which layer is running; expands states for prompts, not for checks | extended |
| `GDNAttnBackend.forward_decode` | `gdn_backend.py:1144` | says which layer is running | as before |
| `GDNAttnBackend._prefill_graph_extend_supported` | `gdn_backend.py:852` | no recorded graphs for prompts | as before |
| `MambaPool.clear_slots` | `mem_cache/memory_pool.py:1436` | also empties the buffer | as before |

The kernel object, a subclass of SGLang's `TritonGDNKernel`, now also has `target_verify`, which runs the check. SGLang
still takes care of the short convolution, also when guesses are wrong.

**The buffer cannot overflow unseen.** The CPU does not know how many tokens were accepted, so it counts 4 per check for
each request, and writes the whole batch back when one request might not have room. A request it does not know counts as
full. Should this ever fail, the kernel leaves the buffer alone and counts the case, and one of the next write-backs
stops the server with an error. No run hit it.

### What is fragile

- `_reconstruct_ssm_from_tuples` is a private function of SGLang. It is only used for a chain of guesses with Triton's
  check kernel, without `--enable-linear-replayssm-spec` and without prefix caching. If SGLang renames it, our plug-in
  does not load. If SGLang stops calling it, for example because `SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH` records
  this step, the next check stops the server with an error.
- No request was thrown out for lack of memory in the server runs. Only the kernel test covers that.
- SGLang still reserves its three vectors per token, which we do not use.

### What is missing

- **Rank 16** (branch `cuda-rank16`): the kernel reads any number of stored rows that is a multiple of 4, and its test
  has states of rank 16. The branch merges without conflicts (tried at `e8d874d`, not run), which brings the name and
  the choice of ranks. A write-back then takes longer.
- **bf16** works in the server as it is (`adaptive-u16-rebasis-bf16-w8-mtp3`, one run, job 25366): 3.472, 3.515 and
  3.491 tokens kept per check on the three texts above, 915 of 1000 GSM8K problems solved. Its speed was not measured.
- **int8, and speed**: `verify_prototype.cu` has to take the place of the Triton kernel behind `GuessingStore.check`. It
  needs the fill level per slot and the overflow check, and rank 16 was not tried there. Also worth doing: packed inputs
  without the extra copies, and fewer small steps around the write-back.

## Recommendation

- One new kernel reads each state once for all 4 tokens and appends 4 rows to the buffer.
- Each request gets its own fill level (`position`). Accepting `n` tokens moves it on by `n`. That is the whole undo.
- All buffers are written back together after every second check. Two checks add at most 8 rows, so the present buffer
  of 8 rows is always enough.
- Always use 3 guesses to begin with. Fewer do not pay up to 256 requests. From about 512 requests with short prompts,
  guessing gains nothing.

## What SGLang 1.0.1 does today

Paths are inside `sglang/srt/` unless they start with `sglang/`.

| step | what happens | where |
|---|---|---|
| guess | the head runs 3 times. It is one full-attention layer: **no recurrent states of its own** | `models/qwen3_5_mtp.py:180` |
| check | the model runs on 4 tokens per request, as a recorded CUDA graph with a fixed 4 tokens | `speculative/eagle_worker_v2.py:1734`, `eagle_worker_common.py:653` |
| linear-attention layers in the check | the kernel reads the state once, walks through the 4 tokens, and **leaves the stored state alone**. It saves three vectors per token (`u`, `k`, `g`, fp32) | `sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py:203` |
| undo | a second kernel reads all states again, applies the accepted tokens, and writes them back | `layers/attention/hybrid_linear_attn_backend.py:1540`, called at `:1947` |
| short convolution before the layer | its window of 3 inputs is copied from the accepted position | `sglang/kernels/ops/mamba/mamba_state_scatter_triton.py:791` |

- This "save the vectors, redo the accepted ones" is the default for a chain of guesses
  (`mem_cache/kv_cache_configurator.py:3968`). It takes 2.9 MiB per request. Only trees of guesses still save a full
  state per token.
- `--enable-linear-replayssm-spec` uses a buffer of the last 16 tokens instead (SGLang #28695). In bf16 it still writes
  the full state at every check. It is faster than the default from 32 requests on, see below, and off unless asked for.
- **Places to plug in.** `target_verify` of the kernel class for the check (ours raises an error today,
  `src/lowrank_qwen/sglang_states.py:178`). `update_mamba_state_after_mtp_verify` for the undo; it runs after sampling,
  outside the recorded graphs, and gets the number of accepted tokens as a tensor on the GPU. SGLang's KDA models
  already have a path there that only rolls back the convolution windows and notes the accepted count. That is just what
  we need.
- `--speculative-adaptive` changes the number of guesses with the batch size. It accepts MTP, because SGLang treats
  `NEXTN` as `EAGLE` (read in the code, not run).

## Where the time goes

Milliseconds per check in the server, Qwen3.5-4B, dense bf16, 3 guesses, AIME prompts, one H200, recorded over 32
checks:

| requests x prompt tokens | 1 x 128 | 8 x 128 | 32 x 128 | 128 x 128 | 256 x 128 | 128 x 4k | 32 x 16k |
|---|---:|---:|---:|---:|---:|---:|---:|
| state: check the guesses | 0.21 | 0.55 | 1.77 | 4.26 | 8.07 | 4.62 | 2.07 |
| state: undo | 0.02 | 0.13 | 0.53 | 2.28 | 4.78 | 2.33 | 0.56 |
| attention | 0.51 | 0.58 | 0.67 | 1.22 | 1.73 | 6.44 | 5.98 |
| rest (feed-forward layers, word choice, guessing) | 4.73 | 4.99 | 5.45 | 11.08 | 19.74 | 11.64 | 5.70 |
| GPU waits | 1.73 | 1.31 | 0 | 0 | 0 | 0 | 0 |
| **whole check** | **7.18** | **7.56** | **8.35** | **18.56** | **34.30** | **24.70** | **13.99** |
| of it, the model's own pass | 3.32 | 3.87 | 5.65 | 12.89 | 23.91 | 17.48 | 9.97 |
| state work, share | 3% | 9% | 28% | 35% | 37% | 28% | 19% |
| tokens kept per check | 3.55 | 3.51 | 3.48 | 3.47 | 3.45 | 3.48 | 3.52 |
| **the same with SGLang's buffer: whole check** | 7.32 | 7.69 | 7.95 | 16.68 | 30.48 | | |
| of it, state work | 0.18 | 0.37 | 1.07 | 4.34 | 8.49 | | |

Jobs 25150 and 25176, with the buffer 25160: `slurm/server_profile.sbatch dense-mtp3-bf16 --text aime --points 32x128
...`, for the buffer with `SGLANG_ARGS="--enable-linear-replayssm-spec"`. Recording slows down small batches: without it
a check takes 4.7 ms at one request and 5.5 at 8 (from the measured speed), and from 32 requests on it agrees within 4%.

- State work is about a third of a check from 128 requests on. That is the most we can save. With long prompts attention
  takes over.
- "Rest" grows with the number of tokens checked, also wrong ones: 1024 tokens per pass at 256 requests. This is what
  makes guessing pay less in large batches.
- The buffer variant saves 5%, 10% and 11% at 32, 128 and 256 requests. **So the dense MTP numbers in our tables are not
  the strongest dense setup.** We should add this flag to the baseline.

## The kernel: 4 tokens, one read

Within a check the write of token 2 depends on that of token 1, and so on. It looks as if the state had to be updated in
between. It does not. Token `t` adds `write_t key_t^T` to the state, so for any vector `x`

    S_t x = decay_t S_(t-1) x + write_t (key_t . x)

1. Multiply the state before the check with all 4 queries and 4 keys at once (one read of the state).
2. Compute the small products `key_s . query_t` and `key_s . key_t` (16 numbers per head).
3. Go through the tokens in order. Each one gives its output and its write, and corrects the products of the later
   tokens.

Step 3 needs no memory traffic. The prototype is `scripts/verify_prototype.cu`, built from the parts of our `decode.cu`.

Milliseconds per check for the 24 layers, average rank 16, recorded graph (`scripts/verify_prototype.py`, job 25171):

| requests | 1 | 8 | 32 | 128 | 256 |
|---|---:|---:|---:|---:|---:|
| ours int8: check 4 tokens | 0.099 | 0.107 | 0.172 | 0.440 | 0.766 |
| + accept (move `position`) | 0.011 | 0.011 | 0.012 | 0.015 | 0.019 |
| + write-back, every 2nd check | 0.056 | 0.056 | 0.060 | 0.225 | 0.450 |
| **ours int8, total** | **0.165** | **0.174** | **0.244** | **0.679** | **1.234** |
| ours bf16, total | 0.158 | 0.173 | 0.291 | 0.870 | 1.574 |
| ours int8, writing back at every check (4 buffer rows) | 0.218 | 0.224 | 0.284 | 0.829 | 1.555 |
| ours int8, 1 guess (2 tokens), total | 0.117 | 0.124 | 0.173 | 0.467 | 0.793 |
| *ours int8 without guessing, per token* | 0.083 | 0.090 | 0.127 | 0.319 | 0.545 |
| SGLang dense bf16, default (in the server) | 0.23 | 0.68 | 2.30 | 6.54 | 12.85 |
| SGLang dense bf16, buffer (in the server) | 0.18 | 0.37 | 1.07 | 4.34 | 8.49 |

Checking 4 tokens costs only 1.8x as much as reading for one at 256 requests, 1.4x at one request.

## Three ways to schedule the write-back

| | A: every check | **B: every 2nd check, all together** | C: each request when its buffer is full |
|---|---|---|---|
| buffer rows per head | 4 | 8, as today | 8 |
| state per request, int8 | about 4.2 MiB | 5.0 MiB | 5.0 MiB |
| fill level | none, always 0 | one number per request | one number per request |
| tokens per write-back | 3.5 | 7 | 7 or a little more |
| ms per check at 32 / 128 / 256 requests | 0.284 / 0.829 / 1.555 | **0.244 / 0.679 / 1.234** | like B when large; more when small, since a write-back runs at every check |
| CUDA graphs | fixed shapes | fixed shapes | fixed shapes, full requests are found on the GPU |
| other numbers of guesses | up to 3 | up to 3; up to 7 if written back at every check | up to 7 |
| new code | least | a little more | most |

**B is the best.** The write-back already treats missing rows as absent, so a buffer with 2 or 7 tokens needs no new
code there. Against A it costs 0.8 MiB per request and saves 14 to 21% of the state work. A and B were timed; C was not,
its column is reasoned.

Two ways not to take:

- **A separate place for guesses, then copying the accepted rows.** One more copy, and nothing gained: rows behind
  `position` are already ignored.
- **SGLang's way (full states, redo the accepted tokens).** Reads all states twice and writes them once per check. This
  is the 12.85 ms above.

Memory per request: 5.0 MiB, against 24 + 2.9 MiB for dense bf16 with MTP. Nothing is added for guessing. The head keeps
its own attention cache, 4 KiB per token of text, in both cases.

**Recorded graphs.** The check has a fixed shape (4 tokens). `position` is read on the GPU when the graph runs.
Accepting and writing back run outside the graph, as today, with shapes that do not depend on how many tokens were
accepted, so the CPU never waits for that number. SGLang can also record the part after the check
(`SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH`, off unless a larger option turns it on). Leave it off: the random seed of
our write-back is drawn on the CPU and would be frozen in a recording.

## Expected speed

Tokens per second, int8, one H200, greedy. MTP always means 3 guesses. **Bold is an estimate.** "Ours, no guessing" is
measured with bf16 states and the old Triton kernels, minus what the CUDA int8 kernels save per step in the kernel race.
The buffer column takes the difference between the two profiles above off the measured time.

| requests x prompt tokens | dense MTP, measured | dense MTP with SGLang's buffer | ours, no guessing | ours + MTP | over dense MTP | over dense MTP with buffer | over ours |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 x 128 | 750 | same | **320** | **760** | 1.01x |  | 2.39x |
| 8 x 128 | 5069 | same | **2450** | **5580** | 1.10x |  | 2.27x |
| 32 x 128 | 13777 | **14500** | **8830** | **18400** | 1.34x | 1.27x | 2.09x |
| 128 x 128 | 23450 | **26000** | **24300** | **33800** | 1.44x | 1.30x | 1.39x |
| 256 x 128 | 24784 | **27700** | **32000** | **36500** | 1.47x | 1.32x | 1.14x |
| 1 x 4k | 750 | same | **310** | **760** | 1.01x |  | 2.42x |
| 8 x 4k | 4672 | same | **2290** | **5100** | 1.09x |  | 2.23x |
| 32 x 4k | 11584 | **12100** | **6980** | **14700** | 1.27x | 1.22x | 2.11x |
| 128 x 4k | 17694 | **19100** | **13400** | **23000** | 1.30x | 1.20x | 1.72x |
| 256 x 4k | 18470 | **20000** | **15900** | **24300** | 1.31x | 1.21x | 1.52x |
| 1 x 16k | 726 | same | **300** | **740** | 1.01x |  | 2.43x |
| 8 x 16k | 3998 | same | **1880** | **4310** | 1.08x |  | 2.29x |
| 32 x 16k | 7883 | **8110** | **4160** | **9220** | 1.17x | 1.14x | 2.22x |
| 128 x 16k | 10169 | **10600** | **5550** | **11700** | 1.15x | 1.10x | 2.11x |
| 1 x 64k | 662 | same | **270** | **670** | 1.01x |  | 2.48x |
| 8 x 64k | 2436 | same | **1080** | **2550** | 1.05x |  | 2.35x |
| 32 x 64k | 3420 | **3460** | **1480** | **3650** | 1.07x | 1.05x | 2.47x |

**How it is estimated.** Time per check of dense MTP = requests x 3.5 / measured speed. Take away its state work, add
ours, both from the tables above. Example, 256 requests, 128 tokens: 36.15 ms - 12.85 ms + 1.23 ms = 24.5 ms for 896
tokens. Swapping kernel times like this worked before: it matched the servers to about 0.3 ms per step up to 256
requests (README, "Kernels explain the servers"), except for SGLang's own buffer, which leaves the GPU idle for a
moment. So the estimate assumes that our code adds no new waits.

- **256 x 16k, 128 x 64k and 256 x 64k do not fit** on one GPU: attention keeps 36 KiB per token with the head, so 256 x
  16k needs 144 GiB.
- **Where guessing stops paying.** Dense: at 256 requests with short prompts it is only 1.07x the speed of dense alone.
  Ours: 1.14x there, and about even at 512 (if a check grows as from 128 to 256 requests: 47 ms for 1792 tokens, 38k
  tokens/s, against 36k to 40k). With longer prompts it always pays, because attention reads its cache once for 4 tokens
  instead of 4 times.
- **Fewer guesses in large batches?** Hardly worth it up to 256 requests: with ours, 2 and 3 guesses come out level
  there.
- **More guesses in small batches?** Not measured. SGLang's own table goes up to 7 for one request. Our buffer allows 7
  if every check is written back.

| ours + MTP, 128-token prompts, estimate | 1 guess | 2 guesses | 3 guesses | no guessing |
|---|---:|---:|---:|---:|
| tokens kept per check (measured, dense) | 1.94 | 2.76 | 3.47 | 1 |
| 128 requests | 30600 | 32700 | **34000** | 24300 |
| 256 requests | 34800 | **37100** | 36800 | 32000 |

Same method as above, with the exact tokens per check (hence 34000 and 36800 instead of 33800 and 36500). Dense state
work with 1 and 2 guesses comes from jobs 25172 and 25184, dense speeds from the grid. Our 3-token check is taken as the
middle between 2 and 4 tokens; it was not timed.

## Accuracy

- **Undoing is exact.** A row counts only below `position`. A rejected row is never read, and the next check overwrites
  it. The one rule: never write back between a check and its acceptance.
- **It is not bit for bit the same as one token at a time.** The check uses its own writes before they are rounded to
  int8; one token at a time reads them back rounded. And buffers are written back after 2 to 8 tokens instead of always
  8, about 7 on average, so there are a few more cuts, and the rounding draws other random numbers.
- **Measured** (`scripts/verify_prototype.py --test`, job 25170, passed): 24 checks with a random number of accepted
  tokens for each request, 3 layers, some missing requests. Guessing is compared with taking only the accepted tokens,
  one by one. "Control" is one by one against itself, with other random numbers. Worst check, difference of the outputs:

| keys | | guessing | control | error to float64: guessing | one by one |
|---|---|---:|---:|---:|---:|
| few directions (the cut loses nothing) | int8 | 2.19% | 2.08% | 1.96% | 2.01% |
| | bf16 | 0.67% | 0.67% | 0.59% | 0.60% |
| fully random (the cut loses most) | int8 | 11.6% | 11.5% | 67.5% | 67.5% |
| | bf16 | 7.7% | 9.0% | 67.9% | 67.8% |

  So guessing changes the result no more than another random seed does. The first run of this test (job 25163) failed: I
  had set a fixed limit of 10% for the state difference with random keys. The control showed that this limit was wrong,
  not the kernel, and replaced it.
- **In the server** the head guesses as well from our slightly different hidden values as from dense ones, and GSM8K
  shows no loss (fp32, see "The first version in the server"). HMMT and LiveCodeBench are still to do.

## Prior work

Undoing guesses by dropping buffered tokens is known. **I found nobody who does it with low-rank or int8 states** (three
searches; absence is hard to prove).

| | idea | what we can take |
|---|---|---|
| [ReplaySSM](https://arxiv.org/abs/2610.13778) | full state plus a buffer of recent inputs; undo moves a pointer; all guesses checked at once. 1.85x and 2.10x vLLM's speculative speed on two 120B models | the same idea as ours, but every read is of a full state. Its buffer has room for `L + T` rows and is written back per request (our C) |
| [SGLang #28511](https://github.com/sgl-project/sglang/issues/28511), [#28695](https://github.com/sgl-project/sglang/pull/28695) (merged) | ReplaySSM in SGLang. +15 to 30% on a 122B model, about level on 35B | the stronger dense baseline |
| [vLLM #47576](https://github.com/vllm-project/vllm/pull/47576) (closed, not merged) | ReplaySSM in vLLM, up to 2.05x at 512 requests | |
| [SpecLA](https://arxiv.org/abs/2607.16673) | keeps the small vectors of each token; applies the accepted ones inside the next check; also trees | fusing write-back and check |
| [HybridSpec](https://arxiv.org/abs/2611.04055) | small triangular system instead of token by token; picks the number of guesses from measured times. 1.54x faster than SGLang's kernels at 4 tokens, 4.04x at 16, one request | a measured cost table to choose the number of guesses |
| [TreeWY](https://arxiv.org/abs/2608.20961), [2608.01651](https://arxiv.org/abs/2608.01651) (Twig; TreeWY cites it as Bole) | the same for trees of guesses | the tree form of our step 3 |
| [LumoTree](https://arxiv.org/abs/2609.23900), [CoPI](https://arxiv.org/abs/2612.23679) | trees on DGX Spark; replay inside the memory chips (simulated) | |
| [FlashInfer `gated_delta_rule_mtp`](https://docs.flashinfer.ai/generated/flashinfer.gdn_decode.gated_delta_rule_mtp.html) | check with full states; its buffer needs fp32 states and a Blackwell GPU | |
| [LeapQuant](https://arxiv.org/html/2609.38166), [FastRebase](https://arxiv.org/abs/2612.28739) | int8 states; low-rank states | neither page speaks of guessing (FastRebase: abstract only) |

I read parts of ReplaySSM, SpecLA, HybridSpec and TreeWY, the GitHub pages by summary, and only the abstracts of
2608.01651, LumoTree and CoPI.

## What else it would work with

| way of guessing | works? | change |
|---|---|---|
| a separate draft model, or guessing from repeated text (n-gram) | yes, the check is the same chain of tokens | none, up to 3 guesses; more need a write-back per check or 16 rows. A draft model with linear attention has to undo its own states too |
| block drafters (DFlash, 8 to 16 guesses) | yes, but not with 8 rows | 16 rows; int8 write-back supports at most 8 today, and 16 made write-backs slower |
| trees of guesses | possible | each token needs its parent instead of "all before it" in step 3, and the accepted branch must be moved to the front of the buffer. SGLang asks for a chain (`topk 1`) in all fast paths, so not now |

## Plan

Steps 2 to 4 are done for fp32, with a Triton kernel in place of step 1.

| step | what | size |
|---|---|---|
| 1 | Kernel: move the prototype next to `decode.cu`, for 2, 3 and 4 tokens; `decode.cu` reads `position` per request as well | the prototype is 400 lines and works; about 100 lines to change, plus its test |
| 2 | Store: `position` per slot, `accept`, write-back every 2nd check, `reset` clears both | about 60 lines in `delayed.py`, tests for new and leaving requests |
| 3 | SGLang: `target_verify`; replace the undo by "convolution windows + accept"; do not reserve the 2.9 MiB per request; keep the check out of the prompt path in `sglang_states.py` | about 150 lines, the riskiest step |
| 4 | Server test: same prompts with and without guessing, tokens kept per check, GSM8K | one setup |
| 5 | Speed table against dense MTP **with** `--enable-linear-replayssm-spec`; then HMMT and LiveCodeBench | about 10 GPU minutes per setup for speed (README); accuracy runs as before |
| 6 | Later, if step 5 shows a need: number of guesses by batch size | SGLang's `--speculative-adaptive`, needs 1-token checks |

## Risks

- **SGLang's schedule around the check.** It is long and changes often. Its own buffered path leaves the GPU idle in
  places. If ours does too, small batches gain nothing.
- **A request that skips a step.** All write-backs happen together, so a request that sits out one of them would
  overflow its buffer. Today's code relies on the same thing. The kernel should refuse to write past the buffer, and a
  test should count such cases.
- **New requests** join with an empty buffer between two write-backs. The write-back handles it, also in the server.
- **Fewer accepted guesses** with our states would lower all estimates in proportion. (In fp32 there are not fewer.)
- **The gain over dense shrinks with long prompts**, to about 1.07x at 32 x 64k. Faster attention helps more there.
