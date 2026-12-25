"""Time decode steps of the recurrent states when they are written back every token, or every few. (needs one GPU)

    python scripts/delay_speed.py --batch-sizes 32 128 256

All 24 linear-attention layers of Qwen3.5-4B on random inputs, outside any server. "every token" is what
the server runs today (`UnevenStore`); the others append to a buffer and fold it in every few
tokens (`delayed.DelayedStore`). Like in the server, the steps run as recorded CUDA graphs: started one by
one from Python, the kernels of a step take 2.5 ms at any batch size. Uneven ranks are the calibrated
ones of `artifacts/ranks/`.
"""

import argparse
import os
import time

import torch

os.environ.setdefault("LOWRANK_QWEN_ADAPTIVE", "adaptive-u16-rebasis-bf16")  # the plug-in insists on a configuration

from lowrank_qwen import uneven
from lowrank_qwen.sglang_adaptive import delayed
from lowrank_qwen.sglang_adaptive.gdn_adaptive import UnevenStore

LAYERS, KEY_HEADS, HEADS, DIM = 24, 16, 32, 128
RANKS = "artifacts/ranks/Qwen3.5-4B.pt"


def recorded(function):
    """`function` as a CUDA graph."""
    function()  # compiles the kernels
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        function()
    return graph.replay


def milliseconds(function, repeats: int) -> float:
    function()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        function()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / repeats * 1e3


class Bench:
    def __init__(self, batch: int):
        self.batch = batch
        self.slots = torch.randperm(batch, device="cuda", dtype=torch.int32) + 1
        self.mixed = torch.randn(batch, (2 * KEY_HEADS + HEADS) * DIM, device="cuda").bfloat16()
        self.a, self.b = torch.randn(2, batch, HEADS, device="cuda").bfloat16()
        self.A_log, self.dt_bias = torch.randn(HEADS, device="cuda") - 3, torch.randn(HEADS, device="cuda")
        self.out = torch.empty(batch, HEADS, DIM, dtype=torch.bfloat16, device="cuda")

    def pool(self, rows: int) -> torch.Tensor:
        return torch.zeros(LAYERS, self.batch + 1, HEADS, 2 * DIM, rows, dtype=torch.bfloat16, device="cuda")

    def fill(self, store):
        for layer in range(LAYERS):
            dense = torch.randn(1, self.batch, HEADS, DIM, DIM, device="cuda") * 0.9 ** torch.arange(DIM, device="cuda")
            store.compress(slice(layer, layer + 1), self.slots, dense)

    def layers(self, store):
        for layer in range(LAYERS):
            store.decode(layer, self.mixed, self.a, self.b, self.A_log, self.dt_bias, self.slots, self.out)

    def every_token(self, columns, average) -> float:
        store = UnevenStore(self.pool(average), KEY_HEADS, DIM, DIM, columns)
        self.fill(store)
        layers = recorded(lambda: self.layers(store))

        def step():
            store.before_decode()
            layers()

        return milliseconds(step, 50)

    def every(self, period, columns, average) -> tuple[float, float]:
        """Milliseconds of one appending step (mean over a period) and of one fold."""
        store = delayed.DelayedStore(self.pool(average + period), KEY_HEADS, DIM, DIM, columns, period)
        self.fill(store)
        layers = recorded(lambda: self.layers(store))
        store.fold(self.slots)
        append = fold = 0.0
        for cycle in range(4):
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(period):
                store.before_decode()
                layers()
                store.steps += 1
            torch.cuda.synchronize()
            appended = time.perf_counter()
            store.fold(self.slots)
            torch.cuda.synchronize()
            if cycle:  # the first one compiles
                append += (appended - started) / 3
                fold += (time.perf_counter() - appended) / 3
        assert store.pool.float().isfinite().all()
        return append / period * 1e3, fold * 1e3


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 128, 256])
    parser.add_argument("--periods", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--averages", type=int, nargs="+", default=[12, 16], help="of the uneven ranks")
    args = parser.parse_args()
    formats = {f"uneven, average {n}": (uneven.load_columns(RANKS, n, LAYERS, HEADS), n) for n in args.averages}
    formats |= {"rank 16 everywhere": (torch.full((LAYERS, HEADS), 16), 16)}
    for batch in args.batch_sizes:
        bench = Bench(batch)
        for name, (columns, average) in formats.items():
            before = bench.every_token(columns, average)
            print(f"batch {batch}, {name}: every token {before:.2f} ms", flush=True)
            for period in args.periods:
                if name.startswith("uneven"):
                    columns = uneven.load_columns(RANKS, average, LAYERS, HEADS, period)
                append, fold = bench.every(period, columns, average)
                total = append + fold / period
                print(
                    f"  every {period:2} tokens: {total:.2f} ms ({before / total:.2f}x) = {append:.2f} per token "
                    f"+ {fold:.2f} per fold",
                    flush=True,
                )


if __name__ == "__main__":
    main()
