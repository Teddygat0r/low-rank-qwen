"""Time the kernels for one token of all KDA layers of a model: SGLang's and ours. (needs one GPU)

    LOWRANK_QWEN_CUDA=decode,fold sbatch --time=00:05:00 slurm/python.sbatch scripts/kda_speed.py
    LOWRANK_QWEN_CUDA=decode,fold sbatch --time=00:10:00 slurm/python.sbatch scripts/kda_speed.py --model glm --ranks glm.pt

Kimi Linear is timed whole. Of GLM-5.3-Flash and Kimi K3 it is what one GPU holds if four or eight share the model. For these
SGLang has a fused kernel (`fused`) that also does the convolution before the states and the gated norm after them. The others and
ours need two more kernels for that, which are timed as `around`: add them before you compare with `fused`.

Random inputs, a recorded CUDA graph. Ours is timed over whole periods, so the write-backs are included, and shown apart as
well. The states of ours have the sizes that `--ranks` leads to (Kimi Linear: `scripts/state_costs.py`). If
that file has fewer layers than the model, they are repeated. Without LOWRANK_QWEN_CUDA ours runs in Triton.
Correctness is not checked here but in `tests/test_sglang_kda.py`, which has to pass with the same LOWRANK_QWEN_CUDA.
"""

import argparse
import functools
import statistics
import time
from dataclasses import dataclass

import torch

from lowrank_qwen import uneven
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW
from lowrank_qwen.sglang_kda.store import KdaStore, layout

DIM = 128


@dataclass(frozen=True)
class Model:
    layers: int
    heads: int  # on one GPU
    all_heads: int
    gate_bound: float | None


MODELS = {
    "kimi-linear": Model(20, 32, 32, None),
    "glm": Model(34, 16, 64, -5.0),
    "k3": Model(69, 12, 96, -5.0),
}


class Inputs:
    def __init__(self, model: Model, batch: int):
        self.model = model
        random = torch.Generator("cuda").manual_seed(0)
        shape, on = (batch, model.heads, DIM), dict(generator=random, device="cuda")
        self.q, self.k, self.v, self.a = (torch.randn(shape, **on).bfloat16() for _ in range(4))
        self.b = torch.randn(shape[:2], **on).bfloat16()
        self.mixed = torch.cat([x.flatten(1) for x in (self.q, self.k, self.v)], dim=1)
        # Channels that remember for one to a few hundred tokens, as in the model.
        self.A_log, self.dt_bias = torch.zeros(model.heads, device="cuda"), 5 * torch.rand(model.heads * DIM, **on) - 6
        self.slots = torch.randperm(batch, device="cuda", dtype=torch.int32)
        self.starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
        self.out = torch.empty(shape, dtype=torch.bfloat16, device="cuda")


def milliseconds(function, prepare=lambda: None, period: int = 1) -> float:
    """Median over 5 rounds of at least 0.1 s each and of whole periods, as a recorded graph."""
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

    repeats = -(-max(10, round(100 / timed(10))) // period) * period
    return statistics.median(timed(repeats) for _ in range(5))


def sglang(name: str, x: Inputs) -> float:
    """A dense step of all layers."""
    from sglang.srt.layers.attention.linear.kernels.kda_cutedsl import CuteDSLKDAKernel
    from sglang.srt.layers.attention.linear.kernels.kda_helion import HelionKDAKernel
    from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

    model = x.model
    if name == "fused":
        return fused(x)
    if name == "leapquant":
        return leapquant(x)
    kernel, _, dtype = name.partition(" ")
    kernel = {"default": TritonKDAKernel, "helion": HelionKDAKernel, "cutedsl": CuteDSLKDAKernel}[kernel]()
    states = torch.zeros(model.layers, len(x.q), model.heads, DIM, DIM, dtype=getattr(torch, dtype), device="cuda")
    common = dict(A_log=x.A_log, dt_bias=x.dt_bias, cache_indices=x.slots, lower_bound=model.gate_bound)

    def step():
        for layer in range(model.layers):
            if isinstance(kernel, CuteDSLKDAKernel):
                parts = (y[None] for y in (x.q, x.k, x.v, x.a, x.b))
                kernel.decode(*parts, ssm_states=states[layer], query_start_loc=x.starts, **common)
            else:
                more = dict(scale=DIM**-0.5, num_v_heads=model.heads, head_v_dim=DIM)
                kernel.packed_decode(x.mixed, x.a.flatten(1), x.b, ssm_states=states[layer], **common, **more)

    return milliseconds(step)


def fused(x: Inputs) -> float:
    """SGLang's kernel for K3 and GLM: convolution, dense float32 states and gated norm in one."""
    from sglang.kernels.ops.attention.kda_fused_decode import covered, kda_fused_decode

    model, batch, width = x.model, len(x.q), x.model.heads * DIM
    states = torch.zeros(model.layers, batch, model.heads, DIM, DIM, device="cuda")
    windows = torch.zeros(model.layers, batch, 3, 3 * width, dtype=torch.bfloat16, device="cuda")
    weights = [torch.full((4, width), 0.25, device="cuda") for _ in range(3)]
    bias, norm, a, gate = torch.zeros(3 * width, device="cuda"), torch.ones(DIM, device="cuda"), x.a.flatten(1), x.v.flatten(1)
    if not covered(x.mixed, a, x.b, windows[0], states[0], x.slots, gate):
        raise ValueError("not built for these heads")

    def step():
        for layer in range(model.layers):
            kda_fused_decode(
                *(x.mixed, a, x.b, windows[layer], *weights, bias, x.A_log, x.dt_bias, gate, norm, states[layer], x.slots),
                scale=DIM**-0.5,
                onorm_eps=1e-6,
                lower_bound=model.gate_bound,
            )

    return milliseconds(step)


def leapquant(x: Inputs) -> float:
    """The authors' own kernels, unchanged: 8-bit states and a buffer of 16 tokens. The write-back is a kernel that runs after
    every token and has work every 16th time; `milliseconds` times whole periods. Needs the environment of setup_leapquant.sh."""
    from leapquant import kernels
    from leapquant.state import LeapQuantState

    for name in ("make_kda_step", "make_flush"):  # all layers have the same shape, so they can share the compiled kernels
        if not hasattr(getattr(kernels, name), "cache_info"):
            setattr(kernels, name, functools.lru_cache(maxsize=None)(getattr(kernels, name)))
    model, batch = x.model, len(x.q)
    slots = x.slots + 1  # it takes slot 0 for padding
    pool = torch.zeros(model.layers, batch + 1, model.heads, DIM, DIM, device="cuda")
    options = dict(H=model.heads, kda=True, gate_lower_bound=model.gate_bound or 0.0, nmax=batch)
    states = [LeapQuantState(layer, **options) for layer in pool]
    for state, layer in zip(states, pool, strict=True):
        for some in slots.split(32):
            layer[some.long()] = torch.randn(len(some), *layer.shape[1:], device="cuda")
            state.quantize(layer, some)

    def step():
        for state, layer in zip(states, pool, strict=True):
            state.decode(layer, x.mixed, x.a, x.b, x.A_log, x.dt_bias, slots, x.out)

    time = milliseconds(step, period=16)
    assert x.out.isfinite().all() and x.out.any(), "LeapQuant's kernel gave no numbers"
    return time


def around(x: Inputs) -> float:
    """The convolution and the gated norm as kernels of their own, as SGLang runs them next to any kernel but `fused`."""
    from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    model, batch, width = x.model, len(x.q), 3 * x.model.heads * DIM
    windows = torch.zeros(model.layers, batch, 3, width, dtype=torch.bfloat16, device="cuda")
    weight, bias = torch.full((width, 4), 0.25, device="cuda"), torch.zeros(width, device="cuda")
    norm = FusedRMSNormGated(DIM, elementwise_affine=True, eps=1e-6, activation="sigmoid", device="cuda")
    mixed = x.mixed.clone()  # the convolution writes into its input

    @torch.no_grad()
    def step():
        for layer in range(model.layers):
            window = windows[layer].transpose(-1, -2)
            causal_conv1d_update(mixed, window, weight, bias, activation="silu", conv_state_indices=x.slots)
            norm(x.q[None], x.v[None])

    return milliseconds(step)


def sizes(config: AdaptiveState, path: str, model: Model) -> torch.Tensor:
    """The columns of the states on the first GPU."""
    layers = len(torch.load(path, weights_only=True)["costs"]["output"]) // model.all_heads
    part = slice(None), slice(0, model.heads)
    columns, _ = layout(config, path, False, layers, model.all_heads, part)
    return columns.repeat(-(-model.layers // layers), 1)[: model.layers]


def ours(name: str, x: Inputs, path: str) -> tuple[float, float]:
    """A read and append of all layers, averaged over a period, and the write-back per token."""
    config, batch, model = AdaptiveState.parse(name), len(x.q), x.model
    columns = sizes(config, path, model)
    int8 = config.dtype == torch.int8
    rows = KdaStore.rows_of_slot(columns, model.heads * (config.columns - config.period - int8), config.period, int8)
    shape = (model.layers, batch, 1, INT8_ROW if int8 else 2 * DIM, rows)
    pool = torch.randn(shape, device="cuda", dtype=torch.bfloat16 if int8 else config.dtype)
    store = KdaStore(pool, model.heads, DIM, DIM, columns, config.period, model.gate_bound, int8=int8)
    store.reset(x.slots)
    store.marks |= (1 << config.period) - 1  # all rows of the buffers are in use

    def read(filled):
        def step():
            for layer in range(model.layers):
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
    parser.add_argument("--model", choices=MODELS, default="kimi-linear")
    parser.add_argument("--ranks", help="what lowrank_qwen.calibrate wrote for this model")
    # `leapquant` too, in its own environment: VENV=.venv-leapquant
    kernels = ["fused", "default float32", "default bfloat16", "helion float32", "cutedsl float32", "cutedsl bfloat16"]
    parser.add_argument("--dense", nargs="*", default=kernels)
    parser.add_argument("--ours", nargs="*", default=["adaptive-u16-bf16-w8-r16", "adaptive-u16-int8-w8-r16"])
    args = parser.parse_args()
    model = MODELS[args.model]
    if not args.ranks and args.model != "kimi-linear":
        parser.error("no ranks are shipped for this model: pass --ranks")
    path = args.ranks or str(uneven.cost_file("moonshotai/Kimi-Linear-48B-A3B-Instruct"))
    print(f"ms per token for {model.layers} layers of {model.heads} heads; ours in CUDA: {sorted(cuda.ENABLED) or 'nothing'}")
    for batch in args.batch_sizes:
        x = Inputs(model, batch)
        print(f"{batch:4d}  {'around: convolution and gated norm':43s} {around(x):7.3f}", flush=True)
        for name in args.dense:
            try:
                print(f"{batch:4d}  SGLang {name:36s} {sglang(name, x):7.3f}", flush=True)
            except Exception as error:  # some kernels are not built for every format
                print(f"{batch:4d}  SGLang {name:36s} failed: {type(error).__name__}: {str(error)[:120]}", flush=True)
        for name in args.ours:
            read, fold = ours(name, x, path)
            print(f"{batch:4d}  {name:43s} {read + fold:7.3f} = {read:.3f} + {fold:.3f} write-back", flush=True)


if __name__ == "__main__":
    main()
