"""Write the buffers of a `DelayedStore` back with the kernels in `fold.cu`."""

import ctypes
import itertools

import torch

from lowrank_qwen import uneven
from lowrank_qwen.sglang_adaptive.cuda.launch import function, launch

_seeds = itertools.count(1)  # so that every fold rounds with other random numbers


def fold(store, slots: torch.Tensor) -> None:
    """`DelayedStore.fold` without resetting the buffers. What `fold.cu` does not have is left to Triton."""
    slots = slots.int()
    for group in store.fold_groups:
        size, *table = group
        dense = size == uneven.DENSE
        built = (dense or size in (4, 8)) and store.period in (4, 8) and store.pool.dtype == torch.bfloat16
        if not built or store.rule != "rebasis":
            store.fold_group(group, slots)
            continue
        assert store.key_dim == store.value_dim == 128 and all(x.dtype == torch.int64 for x in table)
        name = f"{'dense' if dense else 'low_rank'}_{'int8' if store.int8 else 'bf16'}"
        kernel = function("fold.cu", name, (f"RANK={8 if dense else size}", f"PERIOD={store.period}"))
        # Blocks of the same dense state follow each other, so that they find its buffer in a cache.
        parts = store.value_dim // (32 if store.int8 else 16)
        grid = (parts, len(slots), len(table[0])) if dense else (len(slots), len(table[0]), 1)
        seed = ctypes.c_uint32(next(_seeds) * 0x9E3779B1 & 0xFFFFFFFF)
        launch(kernel, grid, (32, 1, 1), store.pool, store.totals, slots, *table, store.slot_rows, store.heads, seed)
