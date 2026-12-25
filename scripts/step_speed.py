"""Time one decode step of the recurrent-state update, per layer, outside any server. (needs one GPU)

    python scripts/step_speed.py --batch-sizes 32 256

Compares SGLang's own dense kernel with the per-request factored update under each rule
(`lowrank_qwen.adaptive`, as separate PyTorch operations and as the fused kernels the server
uses), on random inputs with Qwen3.5-4B's shapes. A second table times the one-off compression
of dense states at the end of a prompt, layer by layer and with all layers in one call. This
isolates what the decompositions cost; `scripts/format_speed.py` compares with other state formats
and `scripts/throughput.py` measures the whole server.
"""

import argparse
import time

import torch
import torch.nn.functional as F
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)

from lowrank_qwen import adaptive
from lowrank_qwen.sglang_adaptive import kernels

KEY_HEADS, HEADS, KEY_DIM, VALUE_DIM, LAYERS = 16, 32, 128, 128, 24


def milliseconds(function, repeats: int = 20) -> float:
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    started = time.time()
    for _ in range(repeats):
        function()
    torch.cuda.synchronize()
    return (time.time() - started) / repeats * 1e3


def time_updates(batch: int, rank: int) -> dict[str, float]:
    """Milliseconds per layer of each kind of state update for `batch` requests decoding one token."""

    def random(*shape):
        return torch.randn(*shape, device="cuda")

    dense_pool = random(batch, HEADS, VALUE_DIM, KEY_DIM)
    q, k, v = (
        random(1, batch, heads, dim).bfloat16() for heads, dim in [(KEY_HEADS, KEY_DIM)] * 2 + [(HEADS, VALUE_DIM)]
    )
    a, b, A_log, dt_bias = (
        random(batch, HEADS).bfloat16(),
        random(batch, HEADS).bfloat16(),
        random(HEADS),
        random(HEADS),
    )
    slots = torch.arange(batch, device="cuda", dtype=torch.int32)
    starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32)  # one token per request

    def dense():
        fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=dense_pool,
            initial_state_indices=slots,
            cu_seqlens=starts,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
        )

    left, right = adaptive.factor(dense_pool, rank)
    query, key = F.normalize(random(batch, HEADS, KEY_DIM), dim=-1), F.normalize(random(batch, HEADS, KEY_DIM), dim=-1)
    value, decay, beta = (
        random(batch, HEADS, VALUE_DIM),
        torch.rand(batch, HEADS).cuda(),
        torch.rand(batch, HEADS).cuda(),
    )

    def factored(rule):
        return lambda: adaptive.step(left, right, query, key, value, decay, beta, rule)

    factored_pool = torch.cat([left, right], dim=-2)  # the plug-in's slot layout

    mixed = torch.cat([q[0].flatten(1), k[0].flatten(1), v[0].flatten(1)], dim=1)
    out = torch.empty_like(v[0])

    def fused(rule):
        return lambda: kernels.step(mixed, a, b, A_log, dt_bias, factored_pool, slots, out, KEY_HEADS, rule)

    timings = {"dense (SGLang kernel)": milliseconds(dense)}
    timings |= {
        f"rank {rank} per request, {rule}, fused kernel": milliseconds(fused(rule)) for rule in ("greedy", "rotate")
    }
    timings |= {
        f"rank {rank} per request, {rule}, PyTorch ops": milliseconds(factored(rule)) for rule in adaptive.RULES
    }
    return timings


def time_compression(prompts: int, rank: int) -> dict[str, float]:
    """Milliseconds to compress the final states of all layers for `prompts` prompts."""
    states = torch.randn(LAYERS, prompts, HEADS, VALUE_DIM, KEY_DIM, device="cuda")

    def layer_by_layer(**options):
        for layer in states:
            adaptive.factor(layer, rank, **options)

    return {
        "layer by layer, PyTorch ops": milliseconds(layer_by_layer, repeats=2),
        "layer by layer, fused Gram-Schmidt": milliseconds(lambda: layer_by_layer(orthonormal=kernels.gram_schmidt)),
        "all layers in one call, fused Gram-Schmidt": milliseconds(
            lambda: adaptive.factor(states, rank, orthonormal=kernels.gram_schmidt)
        ),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 256])
    parser.add_argument("--prompts", type=int, nargs="+", default=[1, 4, 16], help="prompts compressed together")
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()

    print(f"| batch | update | ms per layer | ms for {LAYERS} layers |")
    print("|---:|---|---:|---:|")
    for batch in args.batch_sizes:
        for name, ms in time_updates(batch, args.rank).items():
            print(f"| {batch} | {name} | {ms:.2f} | {ms * LAYERS:.1f} |", flush=True)

    print(f"\n| prompts | compression to rank {args.rank} after a prompt | ms for {LAYERS} layers | ms per prompt |")
    print("|---:|---|---:|---:|")
    for prompts in args.prompts:
        for name, ms in time_compression(prompts, args.rank).items():
            print(f"| {prompts} | {name} | {ms:.2f} | {ms / prompts:.2f} |", flush=True)


if __name__ == "__main__":
    main()
