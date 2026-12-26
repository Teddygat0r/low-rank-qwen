# Guessing tokens ahead with compressed states

Speculative decoding means: guess a few tokens cheaply, let the model check all guesses in one pass, keep the ones it
agrees with. Qwen3.5 ships a small extra head for guessing (MTP). With 3 guesses a check covers 4 tokens per request and
keeps about 3.5 of them. This page says how our low-rank states work with it: first what runs in the server and how fast
it is, then the design behind it.

**Off by default, and experimental**: with the setup below, HMMT was run on the 4B only. To turn it on:

    uv run python -m lowrank_qwen.serve --model-path Qwen/Qwen3.5-4B --port 30000 --speculative-algorithm NEXTN \
        --speculative-eagle-topk 1 --speculative-num-steps 3 --speculative-num-draft-tokens 4 \
        --max-running-requests 256 --mem-fraction-static 0.65

The last line is for many chats at once. Without it SGLang runs at most 48 at a time with guessing and lets the others wait. With 1,000
GSM8K problems waiting that gave only 3,194 and 5,428 tokens per second (job 25847), against 10,499 with it (job 25850).

**Short answer.**

- **Guessing does not hurt accuracy by itself.** With float32 states the dense 4B solves as many HMMT problems with it as without.
- **Our states need a buffer of 12 rows with it**, not 8 ([why](#8-or-12-rows)). `serve` picks that format,
  `adaptive-u16-rebasis-int8-w12-r16`, by itself when guessing is on, unless you give a `--state`. It takes 5.8 MiB per request.
- **Speed with 12 rows**, against ours without guessing: about 2x as fast up to 32 requests, 1.15x at 128, and 7% slower at 256 (short
  prompts). It is level with dense bf16 with MTP up to 32 requests and about 5% faster from 128 on. Dense bf16 loses points on HMMT, though.
  Against dense float32 with MTP it is 1.3x at 32 and about 1.6x from 128 on. (The other setups ran in earlier jobs with other server
  limits, so take a few percent either way as a tie.)
- **8 rows are faster, by 10% to 17% from 32 requests on**, but more HMMT answers stay unfinished. The tables under "Speed" are for 8 rows,
  `adaptive-u16-rebasis-int8-w8-r16-mtp3` in our scripts.

## 8 or 12 rows

New tokens wait in a buffer until they are written back into the compressed state. One check needs room for 4 tokens but keeps only about 3
of them on HMMT. A buffer of 8 rows therefore has to be written back after every second check, which is about every 6 tokens. Every write-back
cuts the state and loses a little, so 6 tokens instead of 8 mean more loss. With 12 rows it happens after every third check, about every 9
tokens. The result on the 4B, in points on HMMT 2026, 12 rows against 8, four runs each: +2.5 ± 3.4 solved and **-5.5 ± 4.0 unfinished**.

Tokens per second, started with `lowrank_qwen.serve` and the flags above, AIME problems of 128 tokens as prompts, median of three:

| requests | 1 | 8 | 32 | 128 | 256 | job |
|---|---:|---:|---:|---:|---:|---|
| **12 rows (default)** | 743 | 5292 | 16010 | 27805 | 29721 | 25848 |
| 12 rows, a second server | 738 | 5218 | 16057 | 27861 | 29738 | 25850 |
| 8 rows | 734 | 5416 | 17597 | 32050 | 34697 | 25849 |

12 rows are slower because their write-back has no CUDA kernel yet and runs on Triton. Reading the state does use CUDA.

## In the server

Qwen3.5-4B, one H200, greedy, at most 512 requests at once. Speeds, answers and the table of a check's time are from
commit `d3f6a03`, whose tests passed. Jobs up to 25539 ran at `f0cd39f` and 25543 to 25559 at `f1770df`, with the same
kernels.

### Speed

This section is about 8 rows; for 12 see [above](#8-or-12-rows). Tokens per second, AIME problems as prompts, at least 900 tokens per request timed, median of two runs. Dense is bf16
with MTP and `--enable-linear-replayssm-spec`, SGLang's own buffer. Attention runs on FlashAttention-3, SGLang's choice
on this GPU:

| requests x prompt tokens | ours, no guessing | dense + MTP | ours + MTP | over dense + MTP | over ours |
|---|---:|---:|---:|---:|---:|
| 1 x 128 | 323 | 740 | **757** | 1.02x | 2.34x |
| 8 x 128 | 2446 | 5275 | **5490** | 1.04x | 2.24x |
| 32 x 128 | 8799 | 15904 | **17571** | 1.10x | 2.00x |
| 128 x 128 | 24160 | 26537 | **31877** | 1.20x | 1.32x |
| 256 x 128 | 32121 | 28427 | **34602** | 1.22x | 1.08x |
| 512 x 128 | 36002 | 29505 | **36224** | 1.23x | 1.01x |
| 1 x 4k | 319 | 751 | **763** | 1.02x | 2.39x |
| 8 x 4k | 2269 | 4962 | **5133** | 1.03x | 2.26x |
| 32 x 4k | 6893 | 13189 | **14387** | 1.09x | 2.09x |
| 128 x 4k | 13223 | 19568 | **22186** | 1.13x | 1.68x |
| 256 x 4k | 15069 | 20536 | **23464** | 1.14x | 1.56x |
| 1 x 16k | 308 | 740 | **755** | 1.02x | 2.45x |
| 8 x 16k | 1860 | 4187 | **4308** | 1.03x | 2.32x |
| 32 x 16k | 4036 | 8657 | **9033** | 1.04x | 2.24x |

The same with FlashInfer's attention, on both sides:

| requests x prompt tokens | ours, no guessing | dense + MTP | ours + MTP | over dense + MTP | over ours |
|---|---:|---:|---:|---:|---:|
| 32 x 128 | 8785 | 12580 | **12645** | 1.01x | 1.44x |
| 128 x 128 | 25194 | 25493 | **29973** | 1.18x | 1.19x |
| 256 x 128 | 33998 | 28415 | **34821** | 1.23x | 1.02x |
| 512 x 128 | 38600 | 30196 | **37455** | 1.24x | 0.97x |
| 32 x 4k | 6950 | 11020 | **11750** | 1.07x | 1.69x |
| 128 x 4k | 14358 | 19422 | **22247** | 1.15x | 1.55x |
| 256 x 4k | 17008 | 20885 | **24167** | 1.16x | 1.42x |
| 32 x 16k | 4239 | 7865 | **8238** | 1.05x | 1.94x |

- **FlashInfer's attention** helps with guessing only from 256 requests on, by up to 3%, and without guessing from 128
  on, by 4% to 13%. At 32 requests with guessing it costs 16% to 28% (short and 4k prompts), on both sides.
- **At 512 requests with short prompts guessing does not pay.** With FlashInfer's attention ours is faster without it.
- **At one request ours is level with dense.** Its speed depends on the text it writes: 716 to 753 in five runs. Dense
  is at 751 there without the buffer (job 25600), so slightly better than in the table.

Jobs: 25568 (ours with guessing), 25569 (dense), 25570 (ours without); with FlashInfer 25579, 25580, 25581. Some ran at
the same time on other GPUs of the node. The points with 1, 8 and 32 requests, repeated five times with none of my other
jobs running, agree within 1.5%: 747, 5519 and 17609 for ours (25598), 741, 5274 and 15962 for dense (25599). Command:

    GRID=1 GRID_FOLDER=mtp MAX_BATCH=512 MEM_FRACTION=0.6 LOWRANK_QWEN_CUDA=decode,fold LABEL=ours-mtp3 \
        sbatch -p background --time=00:12:00 slurm/throughput.sbatch adaptive-u16-rebasis-int8-w8-r16-mtp3 \
        --text aime --window 1024 --repeats 2 --cache-tokens 1500000 \
        --batch-sizes 1 8 32 128 256 512 --contexts 128 4096 16384

For dense: `dense-mtp3-bf16` with `SGLANG_ARGS="--enable-linear-replayssm-spec"`. For FlashInfer's attention:
`SGLANG_ARGS="--decode-attention-backend flashinfer --speculative-attention-mode decode"`.

**The dense baseline.** Tried at 128-token prompts (tokens per second):

| dense with MTP | 8 | 32 | 128 | 256 | job |
|---|---:|---:|---:|---:|---|
| bf16, default | 5127 | 13799 | 23416 | 24846 | 25543 |
| **bf16, `--enable-linear-replayssm-spec`** | **5337** | **15947** | **26291** | **28150** | 25544 |
| the same with FlashInfer's kernels for the states | 5276 | 15913 | 26080 | 27872 | 25571 |
| fp32, FlashInfer's kernels for the states | 4744 | 12139 | 17886 | 18787 | 25572 |
| bf16, default, `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1` | 5097 | 13902 | 23551 | 24890 | 25546 |

FlashInfer's check on bf16 states without the buffer does not start on an H200 (`initial_state must be float32`, job
25545). The switch in the last row records more steps as CUDA graphs. It changes neither side by more than 1% (ours: job
25547 against 25551). `SGLANG_ENABLE_METADATA_GLUE_GRAPH=1` does nothing either (jobs 25557, 25558).

### Where the time of a check goes

Milliseconds per check, 128-token prompts, recorded over 32 checks (ours: job 25576, dense with the buffer: 25578):

| | ours, 32 | dense, 32 | ours, 256 | dense, 256 |
|---|---:|---:|---:|---:|
| state: check the guesses | 0.25 | 0.44 | 1.17 | 3.04 |
| state: write-back | 0.09 | 0.64 | 0.67 | 5.46 |
| undo, with the short convolution's window | 0.06 | 0.03 | 0.54 | 0.23 |
| attention | 0.68 | 0.68 | 1.89 | 1.80 |
| copies | 0.13 | 0.13 | 0.76 | 0.75 |
| rest (feed-forward layers, word choice, guessing) | 5.18 | 5.14 | 19.41 | 18.91 |
| **GPU busy** (some of it runs side by side) | **6.2** | **6.9** | **24.3** | **30.1** |
| whole check, from the measured speed | 6.4 | 7.0 | 25.6 | 31.2 |

- **State work is now 6% of a check at 32 requests and 10% at 256**, against 16% and 29% for dense. More speed has to
  come from the rest.
- **The gap at few requests was made by the recording.** The first version seemed to leave the GPU idle for 0.33 ms per
  check at 32 requests. A trace of the CPU shows what it is: the GPU has finished, and SGLang's CPU loop (sort out the
  results, plan the next step, launch it) is not back yet. That loop takes as long with dense states (15.6 ms per check
  under the tracer, ours 15.8; jobs 25538 and 25539), but the dense GPU finishes later, so less of it shows. Recording
  slows the loop down. Without recording, the last two rows leave about 0.15 ms per check at 32 requests, for ours and
  for dense. There the CPU waits for the GPU, 0.5 ms per check (job 25559, with a clock added to a copy of the code).
- **At 1 and 8 requests CPU and GPU take equally long.** A check takes 4.8 and 5.1 ms, and the GPU is busy for 4.7 and
  5.0 of it (job 25553). The CPU hardly ever waits. Our own part of its work was 0.24 ms per check; launching our
  kernels now takes about a third less.
- SGLang's packed inputs go to our kernel without a copy.

### Accuracy

**The head guesses as well with our states as with dense ones.** Tokens kept per check, greedy, same prompts, two runs:

| | ours, int8 | dense fp32 |
|---|---:|---:|
| GSM8K, 1000 answers of about 350 tokens | 3.484, 3.482 | 3.474, 3.473 |
| AIME with reasoning, 64 answers of 4096 tokens | 3.501, 3.499 | 3.487 |
| 16 prompts of 16,384 tokens, 1000 new tokens | 3.488, 3.470 | 3.469 |

Dense is from the first version's jobs (25340 to 25347).

**GSM8K, 1000 problems, two runs each, 8 rows:** 924 and 929 solved with guessing, 926 and 924 without. Paired by problem,
guessing changes the result by +0.2 ± 0.7 points. Through `serve`, 12 rows solve 924, 929 and 923 (jobs 25847, 25850) and 8 rows 923 (25849).

#### HMMT and LiveCodeBench

HMMT 2026, 132 answers per run of up to 81,920 tokens. The commas separate runs:

| | 4B: solved | unfinished | 9B: solved | unfinished |
|---|---:|---:|---:|---:|
| dense fp32 | 84, 84 | 18, 28 | 93, 91 | 20, 20 |
| dense fp32, guessing | 85, 84 | 18, 24 | not run | |
| dense bf16 | 65, 64 | 65, 62 | 73, 72 | 55, 56 |
| dense bf16, guessing | 75, 69 | 50, 50 | not run | |
| ours | 84, 78 | 27, 27 | 94, 92 | 17, 21 |
| ours, guessing, 8 rows | 80, 83, 85, 74 | 29, 39, 30, 41 | 96, 93 | 18, 20 |
| **ours, guessing, 12 rows** (default) | 83, 86, 85, 81 | 26, 26, 28, 30 | not run | |

- **Guessing alone changes nothing we can measure**: dense fp32 solves +0.4 ± 3.8 points with it, and -1.5 ± 4.3 stay unfinished.
- **Dense bf16 loses with and without guessing**, and less with it: 9.3 ± 5.6 points against fp32 instead of 15. An earlier version of this page
  had only the bf16 runs with guessing and took their loss for an effect of guessing.
- **Ours with 12 rows** solves as many as dense fp32 (-0.4 ± 3.1 points against its four runs), and 4.2 ± 3.8 points more stay unfinished. That is
  no more than ours without guessing ([results.md](results.md#the-default-setup-on-hmmt)).
- The 9B shows no loss with 8 rows. The [token test](results.md#are-the-tokens-drawn-as-they-should-be) agrees with all this on the 4B.

LiveCodeBench, 9B, ours with 8 rows: 86 and 81 of 131 with guessing, 88 and 83 without.

**Guessing changes our answers no more than running the server a second time does.** Greedy answers go apart at some
point, since the rounding draws other random numbers and one other token changes the rest:

| | GSM8K, identical answers | GSM8K, tokens until the first difference | AIME | 16k prompts |
|---|---:|---:|---:|---:|
| with against without guessing, two pairs | 196, 221 of 1000 | 173, 184 | 165, 149 | 152, 250 |
| without guessing: second run against first | 194 | 172 | 155 | 171 |
| with guessing: second run against first | 210 | 179 | 168 | 179 |

Jobs: 25576 with guessing, 25577 without.

### Tests of the kernels

`test_guessing`, `test_cuda_check`, `test_cuda_decode`, `test_cuda_fold` and `test_delayed`: 256 passed, 8 skipped (job
25566). What the new ones do:

- **One check against float64** (`tests/test_cuda_check.py`): 4B and 27B (32 and 48 heads), bf16 and int8, 2 and 4
  tokens, all sizes of states. Rows beyond the fill level are poisoned with large numbers, and some requests have no
  room. The outputs are off by at most 0.26% of their size, the rounding of the bf16 output itself. New rows are off
  by less than one step of int8, or half of one of bf16. Nothing else in memory changes, and requests without room are
  left alone and counted.
- **40 checks in a row** (`tests/test_guessing.py`), with random numbers of accepted tokens. Requests sit out checks
  (138 times) and write-backs (81), end (62), and are thrown out and start again (20). Largest difference of the
  outputs:

| int8, 4B | guessing to one at a time | control: other rounding | control: tokens in other rows | guessing to float64 | one at a time to float64 |
|---|---:|---:|---:|---:|---:|
| keys from 3 directions, a cut loses nothing | 3.8% | 3.4% | 3.6% | 3.0% | 3.2% |
| random keys, a cut loses the most | 13% | 12% | 13% | 66% | 66% |

  With bf16 the first row is 1.3%, 1.3%, 1.3%, 1.0% and 1.0%. In fp32, where nothing is rounded, guessing and one at a
  time agree to 6e-7. So guessing adds no error of its own; the limits in the tests are tied to these controls.

### How it hangs on SGLang

`sglang_adaptive/guessing.py` holds `GuessingStore`, `sglang_adaptive/cuda/` the kernels: `check.cu` reads a state once
for all tokens of a check and appends their rows, `guesses.cu` counts the accepted ones, `fold.cu` and `fold16.cu` write
back. `state.h` is what `check.cu` shares with `decode.cu`, the kernel for one token. fp32 states and other ranks use a
Triton kernel in `guessing.py`; int8 needs CUDA. `sglang_states.py` connects all this. No SGLang file is edited; these
functions are replaced when our plug-in loads (paths inside `sglang/srt/`, version 1.0.1):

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
full. Should this ever fail, the kernel leaves that request's buffer alone and counts the case, and one of the next
write-backs stops the server with an error. No run hit it.

### What is fragile

- `_reconstruct_ssm_from_tuples` is a private function of SGLang. It is only used for a chain of guesses with Triton's
  check kernel, without `--enable-linear-replayssm-spec` and without prefix caching. If SGLang renames it, our plug-in
  does not load. If SGLang stops calling it, the GPU has counted fewer answers than checks, and a write-back soon after
  stops the server with an error.
- SGLang may record that step in a CUDA graph (`SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH`). This works: nothing in it
  is decided on the CPU (job 25547, tokens per check and speed as usual; no GSM8K).
- No request was thrown out for lack of memory in the server runs. Only the kernel test covers that.
- SGLang still reserves its three vectors per token, which we do not use.

### What is missing

- HMMT with 12 rows on the 9B, and dense runs with guessing there.
- A write-back in CUDA for 12 rows.
- The 27B in the server. Its kernels are tested, with 48 heads.
- bf16 with the CUDA kernels in the server. They are tested, and timed on their own.
- Other numbers of guesses. The CUDA kernel can check 1 or 3.

### The first version

`adaptive-u16-rebasis-w8-mtp3`: fp32, ranks 4, 8 and full, a check kernel in Triton. It was built to be right, not fast.
1024-token prompts, all fp32: 13758 tokens per second at 32 requests and 24927 at 256, against 12891 and 19434 for dense
with MTP. GSM8K, two runs each: 914 and 915 with guessing, 919 and 916 without; dense 921 and 919 with, 922 and 922
without. Jobs 25340 to 25366.

# The design

## The idea in short

- One new kernel reads each state once for all 4 tokens and appends 4 rows to the buffer.
- Each request gets its own fill level (`position` here, `filled` in the code). Accepting `n` tokens moves it on by `n`.
  That is the whole undo.
- All buffers are written back together after every second check. Two checks add at most 8 rows, so a buffer
  of 8 rows is always enough. (The default is now 12 rows and every third check, [see above](#8-or-12-rows).)
- Always use 3 guesses to begin with. Fewer hardly pay up to 256 requests. From about 512 requests with short prompts,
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
- **Places to plug in.** `target_verify` of the kernel class for the check. `update_mamba_state_after_mtp_verify` for
  the undo; it runs after sampling, outside the recorded graphs, and gets the number of accepted tokens as a tensor on
  the GPU. SGLang's KDA models already have a path there that only rolls back the convolution windows and notes the
  accepted count. That is just what we need.
- `--speculative-adaptive` changes the number of guesses with the batch size. It accepts MTP, because SGLang treats
  `NEXTN` as `EAGLE` (read in the code, not run).

## Where the time goes with dense states

Milliseconds per check in the server, Qwen3.5-4B, dense bf16 without the buffer, 3 guesses, AIME prompts, one H200,
recorded over 32 checks:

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
- The buffer variant saves 5%, 10% and 11% at 32, 128 and 256 requests. It is our baseline above.

## The kernel: 4 tokens, one read

Within a check the write of token 2 depends on that of token 1, and so on. It looks as if the state had to be updated in
between. It does not. Token `t` adds `write_t key_t^T` to the state, so for any vector `x`

    S_t x = decay_t S_(t-1) x + write_t (key_t . x)

1. Multiply the state before the check with all 4 queries and 4 keys at once (one read of the state).
2. Compute the small products `key_s . query_t` and `key_s . key_t` (16 numbers per head).
3. Go through the tokens in order. Each one gives its output and its write, and corrects the products of the later
   tokens.

Step 3 needs no memory traffic. The kernel is `sglang_adaptive/cuda/check.cu`.

Milliseconds per check for the 24 layers, average rank 16 with rank 16 among the sizes (`-r16`), recorded graph
(`scripts/check_speed.py`, job 25601):

| requests | 1 | 8 | 32 | 128 | 256 | 512 |
|---|---:|---:|---:|---:|---:|---:|
| ours int8: check 4 tokens | 0.112 | 0.120 | 0.203 | 0.496 | 0.870 | 1.666 |
| + count the accepted tokens | 0.018 | 0.018 | 0.018 | 0.018 | 0.018 | 0.018 |
| + write-back, every 2nd check | 0.068 | 0.068 | 0.076 | 0.287 | 0.569 | 1.141 |
| **ours int8, total** | **0.197** | **0.205** | **0.297** | **0.800** | **1.457** | **2.824** |
| ours int8 without rank 16 | 0.183 | 0.192 | 0.258 | 0.700 | 1.272 | 2.474 |
| ours bf16, total | 0.181 | 0.198 | 0.320 | 0.909 | 1.654 | 3.194 |
| *ours int8 without guessing, per token* | 0.083 | 0.091 | 0.134 | 0.339 | 0.581 | 1.094 |
| SGLang dense bf16, default (in the server) | 0.23 | 0.68 | 2.30 | 6.54 | 12.85 | |
| SGLang dense bf16, buffer (in the server) | 0.18 | 0.37 | 1.07 | 4.34 | 8.49 | |

- **Rank 16** costs 0.19 ms at 256 requests: 0.06 for reading and 0.13 for the write-back, whose cut has more columns to
  sort out.
- **The fill level per request** costs 2% of the reading. The prototype, with one level for all, took 0.76 ms to read;
  now it is 0.81 without rank 16. The other 4% I cannot explain.
- Checking 4 tokens costs twice as much as reading for one at 256 requests, 1.7x at one request.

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
code there. Against A it costs 0.8 MiB per request and saves 14 to 21% of the state work. A and B were timed with the
prototype, without rank 16; C was not, its column is reasoned.

Two ways not to take:

- **A separate place for guesses, then copying the accepted rows.** One more copy, and nothing gained: rows behind
  `position` are already ignored.
- **SGLang's way (full states, redo the accepted tokens).** Reads all states twice and writes them once per check. This
  is the 12.85 ms above.

Memory per request: 5.0 MiB, against 24 + 2.9 MiB for dense bf16 with MTP. Nothing is added for guessing. The head keeps
its own attention cache, 4 KiB per token of text, in both cases.

**Recorded graphs.** The check has a fixed shape (4 tokens). `position` is read on the GPU when the graph runs.
Writing back runs outside the graph, before the check, with shapes that do not depend on how many tokens were accepted,
so the CPU never waits for that number. Counting the accepted tokens may be recorded or not. A write-back must not be
recorded: its random seed is drawn on the CPU and would be frozen.

## The estimate, and what else it says

Before the kernels were in the server I estimated the speed by swapping kernel times in the measured checks. It said
18400, 33800 and 36500 tokens per second at 32, 128 and 256 requests with short prompts; measured are 17571, 31877 and
34602, about 5% less. SGLang's buffer is faster than I had estimated at 32 requests (15904 instead of 14500). So the
gain over it is smaller than the 1.2x to 1.3x I had expected.

- **256 x 16k, 128 x 64k and 256 x 64k do not fit** on one GPU: attention keeps 36 KiB per token with the head, so 256 x
  16k needs 144 GiB.
- **Fewer guesses in large batches?** Hardly worth it up to 256 requests: by the same estimate 2 and 3 guesses come out
  level there (37100 and 36800 tokens per second), and 1 guess behind (34800). Not measured.
- **More guesses in small batches?** Not measured. SGLang's own table goes up to 7 for one request. Our buffer allows 7
  if every check is written back.

## Accuracy

- **Undoing is exact.** A row counts only below `position`. A rejected row is never read, and the next check overwrites
  it. The one rule: never write back between a check and its acceptance.
- **It is not bit for bit the same as one token at a time.** The check uses its own writes before they are rounded to
  int8; one token at a time reads them back rounded. And buffers are written back after 2 to 8 tokens instead of always
  8, about 7 on average, so there are a few more cuts, and the rounding draws other random numbers.
- **It adds no error of its own**, see "Tests of the kernels" and "Accuracy" above.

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

## Risks

- **SGLang's schedule around the check.** It is long and changes often.
- **A request that skips a step.** All write-backs happen together, so a request that sits out one of them could
  overflow its buffer. The CPU's worst-case count covers this, the kernel refuses to write past the buffer, and the test
  has such requests.
- **The gain over dense shrinks with long prompts**, because attention takes over. Faster attention helps more there.
- **Next, if wanted:** the number of guesses by batch size. SGLang's `--speculative-adaptive` needs checks of 1 token.
