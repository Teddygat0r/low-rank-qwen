"""Write the buffers of a `DelayedStore` back with the kernels in `fold.cu`, for rank 16 `fold16.cu`, and for KDA states
in int8 `fold_kda.cu` and, if they are of full size, `fold_full.cu`."""

import ctypes
import itertools

import torch

from lowrank_qwen import adaptive, uneven
from lowrank_qwen.sglang_adaptive.cuda.launch import function, launch

DIRECTIONS = 4  # of `full_layout.h`

_seeds = itertools.count(1)  # so that every fold rounds with other random numbers


def fold(store, slots: torch.Tensor) -> None:
    """`DelayedStore.fold` without resetting the buffers. Other sizes and periods are left to Triton.

    `store` may also be a `KdaStore`, with `decays` and `marks` instead of `totals`; cuts with weights are left to Triton.
    """
    slots, kda = slots.int(), hasattr(store, "marks")
    totals = store.decays if kda else store.totals
    for group in store.fold_groups:
        size, *table = group
        dense = size == uneven.DENSE
        built = (dense or size in (4, 8, 16)) and store.period in (4, 8) and store.pool.dtype == torch.bfloat16
        if not built or store.rule != "weakest" or (kda and store.weighted):
            store.fold_group(group, slots)
            continue
        assert store.key_dim == store.value_dim == 128 and all(x.dtype == torch.int64 for x in table)
        kind = "dense" if dense else "rank_16" if size == 16 else "low_rank"
        name, defines = f"{kind}_{'int8' if store.int8 else 'bf16'}", (f"PERIOD={store.period}",)
        defines += ("KDA=1",) if kda else ()
        more = (store.marks, store.layer_marks[size], store.marks.shape[1]) if kda else ()
        whole = kda and store.int8 and dense  # a block has a whole state
        if whole:
            kernel = function("fold_full.cu", "dense", defines)
            more += (adaptive._probe(store.value_dim, DIRECTIONS, store.pool.device),)
        elif kda and store.int8:
            kernel = function("fold_kda.cu", "low_rank", (f"RANK={size}", *defines))
        elif size == 16:
            kernel = function("fold16.cu", name, defines)
        else:
            kernel = function("fold.cu", name, (f"RANK={8 if dense else size}", *defines))
        # Blocks of the same dense state follow each other, so that they find its buffer in a cache.
        parts = store.value_dim // (32 if store.int8 else 16)
        grid = (parts, len(slots), len(table[0])) if dense and not whole else (len(slots), len(table[0]), 1)
        seed = ctypes.c_uint32(next(_seeds) * 0x9E3779B1 & 0xFFFFFFFF)
        block = (128 if whole else 32, 1, 1)
        launch(kernel, grid, block, store.pool, totals, slots, *table, store.slot_rows, store.heads, seed, *more)
