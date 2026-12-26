"""Time the recurrent states of every method that buffers tokens, written back every 4, 8 or 16 tokens. (needs one GPU)

    VENV=.venv-leapquant sbatch -p background --time=00:10:00 slurm/python.sbatch \\
        scripts/buffer_speed.py --batch-sizes 256 --methods ours fastrebase

Milliseconds per token for all linear-attention layers of Qwen3.5-4B on random inputs, outside any server. As
in the server, a decode step is a recorded CUDA graph and what a method does every few tokens runs after it.
The ranks are those that each method chooses for this model. `average-12` and `average-16` are ours in bf16 and int8,
`average-12-r16` and `average-16-r16` the same with rank 16 allowed.
"""

import argparse
import os
import statistics
import time

import torch

os.environ.setdefault("LOWRANK_QWEN_ADAPTIVE", "adaptive-u16-rebasis-bf16")  # the plug-in insists on a configuration

from delay_speed import DIM, HEADS, KEY_HEADS, LAYERS, RANKS, Bench, recorded

from lowrank_qwen import uneven
from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW, DelayedStore
from lowrank_qwen.sglang_adaptive.gdn_adaptive import UnevenStore
from lowrank_qwen.sglang_baselines import kernels
from lowrank_qwen.sglang_baselines.buffered import FastRebaseStore, SinkStateStore
from lowrank_qwen.spectra import Spectra, calibrated_ranks

SPECTRA = "artifacts/spectra/Qwen3.5-4B.pt"
STEPS = 48  # a multiple of every period


def delayed_store(batch: int, columns: torch.Tensor, period: int, rule: str, dtype=torch.bfloat16) -> DelayedStore:
    rows = -(-int(columns.sum()) // (LAYERS * HEADS)) + period
    rows += rows % 2  # keeps the rows of a layer divisible by the size of a dense state
    pool = torch.zeros(LAYERS, batch + 1, HEADS, 2 * DIM, rows, device="cuda", dtype=dtype)
    return DelayedStore(pool, KEY_HEADS, DIM, DIM, columns, period, rule)


def dense_pool(batch: int, dtype=torch.float32) -> torch.Tensor:
    return torch.zeros(LAYERS, batch + 1, HEADS, DIM, DIM, device="cuda", dtype=dtype)


def own_ranks(sizes=(4, 8, 16, 32, 64)) -> torch.Tensor:
    """FastRebase's ranks for this model, rounded up to `sizes`; 64 is a dense state."""
    ranks = calibrated_ranks(Spectra.load(SPECTRA))
    ranks = torch.where(ranks == 0, uneven.DENSE, ranks)
    return torch.tensor(sizes)[torch.bucketize(ranks, torch.tensor(sizes))]


def int8_store(batch: int, average: int, period: int, ranks=(4, 8)) -> DelayedStore:
    columns = uneven_ranks(average, ranks)
    rows = average + period + 1
    pool = torch.zeros(LAYERS, batch + 1, HEADS, INT8_ROW, rows, device="cuda", dtype=torch.bfloat16)
    return DelayedStore(pool, KEY_HEADS, DIM, DIM, columns, period, int8=True)


def uneven_ranks(average: int, ranks: tuple[int, ...]) -> torch.Tensor:
    cost = torch.load(RANKS, weights_only=True)["costs"]["output"]
    return uneven.allocate(cost, average, ranks).view(LAYERS, HEADS)


def stores(method: str, batch: int, periods: list[int]):
    """`(name, store)` of the variants of a method."""
    if method == "ours":
        columns = uneven_ranks(12, (4, 8, 16))
        pool = torch.zeros(LAYERS, batch + 1, HEADS, 2 * DIM, 12, device="cuda", dtype=torch.bfloat16)
        yield "ours, bf16, every token", UnevenStore(pool, KEY_HEADS, DIM, DIM, columns)
    for period in periods:
        if method == "ours":
            yield (
                f"ours, bf16, every {period}",
                delayed_store(batch, uneven_ranks(12, uneven.ranks_for(period)), period, "rebasis"),
            )
        elif method.startswith("average-") and period <= 8:
            average, more = int(method.split("-")[1]), method.endswith("-r16")
            ranks, name = uneven.ranks_for(period, more), f"average {average}{' with rank 16' * more}"
            yield (
                f"{name}, bf16, every {period}",
                delayed_store(batch, uneven_ranks(average, ranks), period, "rebasis"),
            )
            yield f"{name}, int8, every {period}", int8_store(batch, average, period, ranks)
        elif method == "fastrebase":
            for ranks in ((4, 8), (4, 8, 16)):
                name = f"FastRebase's update at our ranks {ranks}, bf16, every {period}"
                yield name, delayed_store(batch, uneven_ranks(12, ranks), period, "fastrebase")
        elif method == "fastrebase-own-ranks":
            for dtype in (torch.float32, torch.bfloat16):
                yield (
                    f"FastRebase, one-pass kernel, own ranks, {dtype}, every {period}",
                    delayed_store(batch, own_ranks(), period, "fastrebase", dtype),
                )
        elif method == "leapquant":
            from lowrank_qwen.sglang_baselines.leapquant_store import LeapQuantStore

            yield f"LeapQuant, every {period}", LeapQuantStore(dense_pool(batch), KEY_HEADS, period)
        elif method == "fastrebase-rebuild" and period == 16:
            yield (
                "FastRebase, first rebuild, float32, every 16",
                FastRebaseStore(dense_pool(batch), KEY_HEADS, calibrated_ranks(Spectra.load(SPECTRA))),
            )
        elif method == "sinkstate-rebuild" and period == 8:
            kernels.SMALL_SVD = False
            yield "SinkState, first rebuild, float32, every 8", SinkStateStore(dense_pool(batch), KEY_HEADS)
            kernels.SMALL_SVD = True
        elif method == "sinkstate":
            for dtype in (torch.float32, torch.bfloat16):
                name = f"SinkState, one-pass kernel, {dtype}, every {period}"
                yield name, SinkStateStore(dense_pool(batch, dtype), KEY_HEADS, period=period)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 128, 256])
    parser.add_argument("--periods", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=5, help="the times are medians over so many")
    args = parser.parse_args()
    for batch in args.batch_sizes:
        bench = Bench(batch)
        for method in args.methods:
            for name, store in stores(method, batch, args.periods):
                bench.fill(store)
                layers = recorded(lambda bench=bench, store=store: bench.layers(store))
                bench.fill(store)
                times = {"all": [], "decode only": []}
                for timed in ("", *("all", "decode only") * args.rounds):  # the first round compiles
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    for _ in range(STEPS):
                        store.before_decode()
                        layers()
                        if timed != "decode only":
                            store.after_decode(bench.slots)
                        elif hasattr(store, "steps"):
                            store.steps += 1
                    torch.cuda.synchronize()
                    times.setdefault(timed, []).append((time.perf_counter() - started) / STEPS * 1e3)
                total, decode = (statistics.median(times[timed]) for timed in ("all", "decode only"))
                print(f"batch {batch}: {total:.3f} ms, {decode:.3f} without writing back | {name}", flush=True)
                del store, layers


if __name__ == "__main__":
    main()
