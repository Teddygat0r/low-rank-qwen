"""Milliseconds per check of guessed tokens on our compressed states, for the 24 linear-attention layers of Qwen3.5-4B
(`GuessingStore`, docs/spec-dec.md), as recorded CUDA graphs. Needs one GPU.

    LOWRANK_QWEN_CUDA=decode,fold sbatch -p background --time=00:03:00 slurm/python.sbatch scripts/check_speed.py

A check reads the states and appends a row per token, once with an empty buffer and once with a half-full one, then the
accepted tokens are counted. A write-back follows after every `period // tokens` checks. For comparison: one token with
the same kernels (`one token`), which is what the server does without guessing.
"""

import argparse
import time

import torch
from buffer_speed import delayed_store, int8_store, uneven_ranks
from race_kernels import DIM, HEADS, KEY_HEADS, LAYERS

from lowrank_qwen import uneven
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_adaptive.guessing import GuessingStore


def recorded(body):
    body()  # compiles
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    return graph


def milliseconds(run) -> float:
    def measure(repeats: int) -> float:
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(repeats):
            run()
        torch.cuda.synchronize()
        return (time.perf_counter() - started) / repeats * 1e3

    return measure(max(20, round(80 / measure(20))))


def speed(kind: str, ranks: tuple[int, ...], batch: int, period: int, tokens: int) -> None:
    torch.manual_seed(0)
    if kind == "int8":
        store = int8_store(batch, 16, period, ranks)
    else:
        dtype = torch.bfloat16 if kind == "bf16" else torch.float32
        store = delayed_store(batch, uneven_ranks(16, ranks), period, "rebasis", dtype)
    table = (KEY_HEADS, DIM, DIM, store.columns, period, "rebasis", store.int8)
    guessing = GuessingStore(store.pool, *table, tokens=tokens)
    slots = torch.randperm(batch, device="cuda", dtype=torch.int32) + 1
    dense = torch.randn(LAYERS, 1, HEADS, DIM, DIM, device="cuda") * 0.9 ** torch.arange(DIM, device="cuda")
    for some in slots.split(16):
        store.compress(slice(0, LAYERS), some, dense.expand(-1, len(some), -1, -1, -1))
    mixed = torch.randn(batch * tokens, (2 * KEY_HEADS + HEADS) * DIM, device="cuda").bfloat16()
    a, b = torch.randn(2, batch * tokens, HEADS, device="cuda").bfloat16().unbind()
    A_log, dt_bias = torch.randn(HEADS, device="cuda") - 3, torch.randn(HEADS, device="cuda").bfloat16()
    out = torch.empty(batch * tokens, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
    last = torch.full((batch,), tokens - 1, device="cuda")

    def check():
        for layer in range(LAYERS):
            guessing.check(layer, mixed, a, b, A_log, dt_bias, slots, out)

    graph, times = recorded(check), []
    for filled in range(0, period - tokens + 1, tokens):
        guessing.filled.fill_(filled)
        times.append(milliseconds(graph.replay))
    guessing.filled.zero_()
    accept = milliseconds(lambda: guessing.accept(slots, last))

    def fill():
        guessing.filled.fill_(period)
        guessing.totals.copy_(-0.01 * torch.arange(1, period + 1, device="cuda"))

    def fill_and_fold():
        fill()
        guessing.fold(slots)

    guessing.overflows.zero_()
    torch.cuda.synchronize()
    guessing.overflows_seen.zero_()
    fold = milliseconds(fill_and_fold) - milliseconds(fill)

    def one():
        for layer in range(LAYERS):
            store.decode(layer, mixed[:batch], a[:batch], b[:batch], A_log, dt_bias, slots, out[:batch])

    graph, ones = recorded(one), []
    for row in range(period):
        store.position.fill_(row)
        ones.append(milliseconds(graph.replay))
    per_check = sum(times) / len(times) + accept + fold / len(times)
    print(
        f"{kind}, ranks {ranks}, batch {batch}, period {period}, {tokens} tokens: {per_check:.3f} ms per check = read "
        f"{' '.join(f'{ms:.3f}' for ms in times)}, accept {accept:.3f}, write-back {fold:.3f} every {len(times)}; "
        f"one token: read {sum(ones) / period:.3f}, with write-back {(sum(ones) + fold) / period:.3f}",
        flush=True,
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 128, 256])
    parser.add_argument("--kinds", nargs="+", default=["int8", "bf16"], choices=["int8", "bf16", "fp32"])
    parser.add_argument("--tokens", type=int, default=4)
    args = parser.parse_args()
    print(f"kernels in CUDA: {sorted(cuda.ENABLED)}")
    for kind in args.kinds:
        for ranks in (uneven.ranks_for(8), uneven.ranks_for(8, True)):
            for batch in args.batch_sizes:
                speed(kind, ranks, batch, 8, args.tokens)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
