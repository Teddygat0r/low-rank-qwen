"""Time a whole decode step's recurrent-state work for every state format, outside any server. (needs one GPU)

    VENV=.venv-leapquant sbatch -p background --time=00:10:00 slurm/python.sbatch \
        scripts/format_speed.py artifacts/spectra/Qwen3.5-4B.pt

Runs the same kernels the server runs, for all layers and heads of the model the spectra file
belongs to. SinkState and FastRebase get the ranks the model's real states need, which decide
their speed; the numbers inside the states are random. Uneven ranks (`uneven, average 16`) come from
`artifacts/ranks/` (`calibrate_ranks.py`). `clean-up` is the share of the time
spent folding buffered tokens in.
"""

import argparse
import os
import time
from pathlib import Path

import torch

from lowrank_qwen import adaptive, uneven
from lowrank_qwen.sglang_adaptive import kernels as adaptive_kernels
from lowrank_qwen.sglang_baselines.buffered import DENSE, FastRebaseStore, SinkStateStore
from lowrank_qwen.sglang_states import DenseStore, StateStore
from lowrank_qwen.spectra import Spectra, calibrated_ranks, relative_ranks

KEY_HEADS, DIM = 16, 128  # of all Qwen3.5 models
STEPS = 48  # a multiple of every method's clean-up period


class Ours(StateStore):
    """The decode path of `sglang_adaptive.gdn_adaptive.AdaptiveStore`, whose module patches SGLang on import."""

    def __init__(self, pool, key_heads, rule):
        super().__init__(pool, key_heads)
        self.rule = rule
        repairs = adaptive.AdaptiveState(pool.shape[-1], rule, pool.dtype).repairs_in_turn
        self.turn = torch.zeros(1, dtype=torch.int32, device=pool.device) if repairs else None

    def before_decode(self):
        if self.turn is not None:
            self.turn += 1

    def decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        pool = self.pool[layer]
        adaptive_kernels.step(mixed, a, b, A_log, dt_bias, pool, slots, out, self.key_heads, self.rule, self.turn)


def make_store(name: str, spectra: Spectra, batch: int, model: str) -> StateStore:
    _, layers, heads, _ = spectra.singular_values.shape
    dtype = torch.bfloat16 if name.endswith(" bf16") else torch.float32
    if name.startswith("uneven"):
        os.environ.setdefault("LOWRANK_QWEN_ADAPTIVE", "adaptive-u16-rebasis")  # its module insists on one
        from lowrank_qwen.sglang_adaptive.gdn_adaptive import UnevenStore

        average = int(name.removesuffix(" bf16").rpartition(" ")[2])
        columns = uneven.load_columns(uneven.cost_file(model), average, layers, heads)
        pool = torch.zeros(layers, batch, heads * average, 2 * DIM, device="cuda", dtype=dtype)
        store = UnevenStore(pool, KEY_HEADS, DIM, DIM, columns)
        states = torch.randn(1, 1, heads, DIM, DIM, device="cuda").expand(layers, batch, -1, -1, -1)
        for layer in range(layers):
            store.compress(slice(layer, layer + 1), torch.arange(batch, device="cuda"), states[layer : layer + 1])
        return store
    if name.startswith(("ours", "ReBasis")):
        rank = int(name.removesuffix(" bf16").rpartition(" ")[2])
        states = torch.randn(1, batch, heads, DIM, DIM, device="cuda")
        slots = torch.cat(adaptive.factor(states, rank, orthonormal=adaptive_kernels.gram_schmidt), dim=-2)
        rule = "rotate" if name.startswith("ours") else "rebasis"
        return Ours(slots.to(dtype).repeat(layers, 1, 1, 1, 1), KEY_HEADS, rule)

    pool = torch.randn(layers, batch, heads, DIM, DIM, device="cuda", dtype=dtype) * 1e-2
    if name == "SinkState":
        store = SinkStateStore(pool, KEY_HEADS)
        ranks = relative_ranks(spectra, store.epsilon)
        ranks = torch.where(ranks > store.max_rank, DENSE, ranks).int().transpose(0, 1)  # [layers, prompts, heads]
        store.ranks.copy_(ranks[:, torch.arange(batch) % ranks.shape[1]])
        return store
    if name == "FastRebase":
        return FastRebaseStore(pool, KEY_HEADS, calibrated_ranks(spectra))
    if name == "LeapQuant":
        from lowrank_qwen.sglang_baselines.leapquant_store import LeapQuantStore

        store = LeapQuantStore(pool, KEY_HEADS)
        store.compress(slice(0, layers), torch.arange(batch, device="cuda"), pool.clone())
        return store
    return DenseStore(pool, KEY_HEADS)


def milliseconds_per_step(store: StateStore, heads: int, batch: int, clean_up: bool) -> float:
    layers = len(store.pool)
    mixed = torch.randn(batch, (2 * KEY_HEADS + heads) * DIM, device="cuda").bfloat16()
    a, b = (torch.randn(batch, heads, device="cuda").bfloat16() for _ in range(2))
    A_log, dt_bias = torch.full((heads,), -3.0, device="cuda"), torch.zeros(heads, device="cuda")
    out = torch.empty(batch, heads, DIM, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(batch, device="cuda", dtype=torch.int32)
    ranks = store.ranks.clone() if hasattr(store, "ranks") else None

    def run(steps):
        for _ in range(steps):
            store.before_decode()
            for layer in range(layers):
                store.decode(layer, mixed, a, b, A_log, dt_bias, slots, out)
            if clean_up:
                store.after_decode(slots)
                if ranks is not None:  # random tokens would change them
                    store.ranks.copy_(ranks)
            elif ranks is not None:
                store.steps += 1

    run(STEPS)  # compiles the kernels
    torch.cuda.synchronize()
    started = time.time()
    run(STEPS)
    torch.cuda.synchronize()
    return (time.time() - started) / STEPS * 1e3


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spectra")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 128, 256])
    parser.add_argument(
        "--formats",
        nargs="+",
        default=[
            *("dense", "ours, rank 16", "ours, rank 8", "SinkState", "FastRebase", "LeapQuant"),
            *("dense bf16", "ours, rank 16 bf16", "ours, rank 8 bf16"),
            *("ReBasis, rank 16", "ReBasis, rank 8", "ReBasis, rank 16 bf16", "ReBasis, rank 8 bf16"),
        ],
    )
    args = parser.parse_args()

    spectra = Spectra.load(args.spectra)
    heads = spectra.singular_values.shape[2]
    print(f"{Path(args.spectra).stem}\n\n| batch | format | ms per step | of which clean-up |\n|---:|---|---:|---:|")
    for batch in args.batch_sizes:
        for name in args.formats:
            store = make_store(name, spectra, batch, Path(args.spectra).stem)
            total = milliseconds_per_step(store, heads, batch, clean_up=True)
            clean_up = ""
            if hasattr(store, "ranks"):
                clean_up = f"{total - milliseconds_per_step(store, heads, batch, clean_up=False):.2f}"
            print(f"| {batch} | {name} | {total:.2f} | {clean_up} |", flush=True)
            del store
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
