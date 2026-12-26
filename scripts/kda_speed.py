"""Time the kernels for one token of Kimi Linear's 20 KDA layers: SGLang's and ours. (needs one GPU)

    LOWRANK_QWEN_CUDA=decode,fold sbatch -p background --time=00:05:00 slurm/python.sbatch scripts/kda_speed.py

Random inputs, a recorded CUDA graph. Ours is timed over whole periods, so the write-backs are included, and shown apart as
well. The states of ours have the sizes that `scripts/state_costs.py` chose. Without LOWRANK_QWEN_CUDA ours runs in Triton.
Correctness is not checked here but in `tests/test_sglang_kda.py`, which has to pass with the same LOWRANK_QWEN_CUDA.
"""

import argparse
import statistics
import time

import torch

from lowrank_qwen import uneven
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_kda.store import KdaStore, layout

LAYERS, HEADS, DIM = 20, 32, 128
MODEL = "moonshotai/Kimi-Linear-48B-A3B-Instruct"


class Inputs:
    def __init__(self, batch: int):
        random = torch.Generator("cuda").manual_seed(0)
        shape, on = (batch, HEADS, DIM), dict(generator=random, device="cuda")
        self.q, self.k, self.v, self.a = (torch.randn(shape, **on).bfloat16() for _ in range(4))
        self.b = torch.randn(shape[:2], **on).bfloat16()
        self.mixed = torch.cat([x.flatten(1) for x in (self.q, self.k, self.v)], dim=1)
        # Channels that remember for one to a few hundred tokens, as in the model.
        self.A_log, self.dt_bias = torch.zeros(HEADS, device="cuda"), 5 * torch.rand(HEADS * DIM, **on) - 6
        self.slots = torch.randperm(batch, device="cuda", dtype=torch.int32)
        self.starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
        self.out = torch.empty(shape, dtype=torch.bfloat16, device="cuda")


def milliseconds(function, prepare=lambda: None) -> float:
    """Median over 5 rounds of at least 0.1 s each, as a recorded graph."""
    prepare(), function()  # compiles
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        function()

    def timed(repeats: int) -> float:
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(repeats):
            graph.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - started) / repeats * 1e3

    repeats = max(10, round(100 / timed(10)))
    return statistics.median(timed(repeats) for _ in range(5))


def sglang(name: str, x: Inputs) -> float:
    """A dense step of all layers."""
    from sglang.srt.layers.attention.linear.kernels.kda_cutedsl import CuteDSLKDAKernel
    from sglang.srt.layers.attention.linear.kernels.kda_helion import HelionKDAKernel
    from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

    kernel, _, dtype = name.partition(" ")
    kernel = {"default": TritonKDAKernel, "helion": HelionKDAKernel, "cutedsl": CuteDSLKDAKernel}[kernel]()
    states = torch.zeros(LAYERS, len(x.q), HEADS, DIM, DIM, dtype=getattr(torch, dtype), device="cuda")
    common = dict(A_log=x.A_log, dt_bias=x.dt_bias, cache_indices=x.slots)

    def step():
        for layer in range(LAYERS):
            if isinstance(kernel, CuteDSLKDAKernel):
                parts = (y[None] for y in (x.q, x.k, x.v, x.a, x.b))
                kernel.decode(*parts, ssm_states=states[layer], query_start_loc=x.starts, **common)
            else:
                more = dict(scale=DIM**-0.5, num_v_heads=HEADS, head_v_dim=DIM)
                kernel.packed_decode(x.mixed, x.a.flatten(1), x.b, ssm_states=states[layer], **common, **more)

    return milliseconds(step)


def ours(name: str, x: Inputs) -> tuple[float, float]:
    """A read and append of all layers, averaged over a period, and the write-back per token."""
    config, batch = AdaptiveState.parse(name), len(x.q)
    columns, _ = layout(config, str(uneven.cost_file(MODEL)), False, LAYERS, HEADS)
    average = config.columns
    pool = torch.randn(LAYERS, batch, HEADS, 2 * DIM, average, device="cuda", dtype=config.dtype)
    store = KdaStore(pool, HEADS, DIM, DIM, columns, config.period)
    store.reset(x.slots)
    store.marks |= (1 << config.period) - 1  # all rows of the buffers are in use

    def read(filled):
        def step():
            for layer in range(LAYERS):
                store.decode(layer, x.mixed, x.a.flatten(1), x.b, x.A_log, x.dt_bias, x.slots, x.out)

        store.position.fill_(filled)
        return milliseconds(step)

    def fold():
        if "fold" in cuda.ENABLED:
            from lowrank_qwen.sglang_adaptive.cuda.fold import fold as in_cuda

            in_cuda(store, x.slots)
        else:
            for group in store.fold_groups:
                store.fold_group(group, x.slots)

    return statistics.mean(read(n) for n in range(config.period)), milliseconds(fold) / config.period


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 32, 128, 256])
    parser.add_argument("--dense", nargs="*", default=["default float32", "default bfloat16", "helion float32", "cutedsl float32", "cutedsl bfloat16"])
    parser.add_argument("--ours", nargs="*", default=["adaptive-u16-rebasis-bf16-w8-r16"])
    args = parser.parse_args()
    print(f"ms per token for {LAYERS} layers; ours in CUDA: {sorted(cuda.ENABLED) or 'nothing'}")
    for batch in args.batch_sizes:
        x = Inputs(batch)
        for name in args.dense:
            try:
                print(f"{batch:4d}  SGLang {name:36s} {sglang(name, x):7.3f}", flush=True)
            except Exception as error:  # some kernels are not built for every format
                print(f"{batch:4d}  SGLang {name:36s} failed: {type(error).__name__}: {str(error)[:120]}", flush=True)
        for name in args.ours:
            read, fold = ours(name, x)
            print(f"{batch:4d}  {name:43s} {read + fold:7.3f} = {read:.3f} + {fold:.3f} write-back", flush=True)


if __name__ == "__main__":
    main()
